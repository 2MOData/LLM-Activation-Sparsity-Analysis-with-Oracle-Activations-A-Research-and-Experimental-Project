"""Theme `facts`: recall of well-known, stable facts (subject -> object).

Hand-written list (no CounterFact download). Practice from Meng et al. 2022 (ROME):
the prompt stops right before the object, pairs share the relation and differ by subject.
Objects that are morphological derivations of the subject (France -> French) are avoided,
so the oracle cannot answer by re-reading the subject token (text inversion).
"""

from __future__ import annotations

import random

from .schema import SEED, Example, candidates_question, example_id, pair_id, yes_no

THEME = "facts"
SOURCE = "hand-written list (src/procom/dataset/build_facts.py, docs/dataset_card.md)"

# Each entry is one contrastive pair: ((subject, object), (subject, object)).
CAPITAL_OF = [
    (("Japan", "Tokyo"), ("Italy", "Rome")),
    (("France", "Paris"), ("Germany", "Berlin")),
    (("Spain", "Madrid"), ("Russia", "Moscow")),
    (("Greece", "Athens"), ("Portugal", "Lisbon")),
    (("Austria", "Vienna"), ("Norway", "Oslo")),
    (("Sweden", "Stockholm"), ("Poland", "Warsaw")),
    (("Ireland", "Dublin"), ("Canada", "Ottawa")),
    (("Kenya", "Nairobi"), ("Peru", "Lima")),
    (("Cuba", "Havana"), ("Hungary", "Budapest")),
    (("Finland", "Helsinki"), ("Denmark", "Copenhagen")),
    (("Belgium", "Brussels"), ("China", "Beijing")),
    (("South Korea", "Seoul"), ("Chile", "Santiago")),
]

LANDMARK_CITY = [
    (("The Eiffel Tower", "Paris"), ("The Colosseum", "Rome")),
    (("Big Ben", "London"), ("The Brandenburg Gate", "Berlin")),
    (("The Statue of Liberty", "New York"), ("The Golden Gate Bridge", "San Francisco")),
    (("The Sagrada Familia", "Barcelona"), ("The Kremlin", "Moscow")),
    (("The Acropolis", "Athens"), ("The Space Needle", "Seattle")),
    (("Hagia Sophia", "Istanbul"), ("The Taj Mahal", "Agra")),
    (("The Forbidden City", "Beijing"), ("The Burj Khalifa", "Dubai")),
    (("The Petronas Towers", "Kuala Lumpur"), ("The Charles Bridge", "Prague")),
    (("The CN Tower", "Toronto"), ("The Alhambra", "Granada")),
    (("The Atomium", "Brussels"), ("The Western Wall", "Jerusalem")),
    (("The Prado Museum", "Madrid"), ("The Rijksmuseum", "Amsterdam")),
]

# Countries whose official language name is NOT derived from the country name.
LANGUAGE_OF = [
    (("Brazil", "Portuguese"), ("Colombia", "Spanish")),
    (("Austria", "German"), ("Egypt", "Arabic")),
    (("Iran", "Persian"), ("Israel", "Hebrew")),
    (("Angola", "Portuguese"), ("Senegal", "French")),
    (("Cuba", "Spanish"), ("Saudi Arabia", "Arabic")),
    (("Mozambique", "Portuguese"), ("Venezuela", "Spanish")),
    (("Jordan", "Arabic"), ("Ivory Coast", "French")),
    (("Liechtenstein", "German"), ("Guatemala", "Spanish")),
    (("Costa Rica", "Spanish"), ("Kuwait", "Arabic")),
    (("Panama", "Spanish"), ("Syria", "Arabic")),
]

CURRENCY_OF = [
    (("Japan", "yen"), ("the United Kingdom", "pound")),
    (("Switzerland", "franc"), ("India", "rupee")),
    (("Russia", "ruble"), ("China", "yuan")),
    (("Mexico", "peso"), ("South Korea", "won")),
    (("Thailand", "baht"), ("Sweden", "krona")),
    (("Turkey", "lira"), ("Brazil", "real")),
    (("South Africa", "rand"), ("Israel", "shekel")),
    (("Vietnam", "dong"), ("Hungary", "forint")),
    (("Saudi Arabia", "riyal"), ("Nigeria", "naira")),
    (("Germany", "euro"), ("Australia", "dollar")),
    (("Kenya", "shilling"), ("Indonesia", "rupiah")),
]

# Two-hop: capital -> (bridge) country -> currency or language,
# and landmark -> (bridge) country -> language or capital.
# Entries: (subject, bridge country, object).
TWO_HOP_CURRENCY = [
    (("Tokyo", "Japan", "yen"), ("Moscow", "Russia", "ruble")),
    (("Bangkok", "Thailand", "baht"), ("Stockholm", "Sweden", "krona")),
    (("Seoul", "South Korea", "won"), ("Budapest", "Hungary", "forint")),
    (("Beijing", "China", "yuan"), ("New Delhi", "India", "rupee")),
    (("Mexico City", "Mexico", "peso"), ("Cairo", "Egypt", "pound")),
]
TWO_HOP_LANGUAGE = [
    (("Lisbon", "Portugal", "Portuguese"), ("Warsaw", "Poland", "Polish")),
    (("Athens", "Greece", "Greek"), ("Ankara", "Turkey", "Turkish")),
    (("Tehran", "Iran", "Persian"), ("Hanoi", "Vietnam", "Vietnamese")),
    (("Tokyo", "Japan", "Japanese"), ("Seoul", "South Korea", "Korean")),
    (("Rome", "Italy", "Italian"), ("Paris", "France", "French")),
]
TWO_HOP_LANDMARK_LANGUAGE = [
    (("the Eiffel Tower", "France", "French"), ("the Prado Museum", "Spain", "Spanish")),
    (("the Colosseum", "Italy", "Italian"), ("the Brandenburg Gate", "Germany", "German")),
    (("Mount Fuji", "Japan", "Japanese"), ("the Kremlin", "Russia", "Russian")),
]
TWO_HOP_LANDMARK_CAPITAL = [
    (("the Eiffel Tower", "France", "Paris"), ("the Colosseum", "Italy", "Rome")),
    (("Big Ben", "the United Kingdom", "London"), ("the Brandenburg Gate", "Germany", "Berlin")),
    (("the Acropolis", "Greece", "Athens"), ("the Kremlin", "Russia", "Moscow")),
]

# Closest Wikidata property, for documentation only (Wikidata is not queried).
WIKIDATA = {
    "capital_of": "P36",
    "landmark_city": "P131",
    "language_of": "P37",
    "currency_of": "P38",
}

QUESTIONS = {
    "city": ("Is the model thinking about {x}?", "Which city is the model thinking about?"),
    "language": (
        "Is the model thinking about the {x} language?",
        "Which language is the model thinking about?",
    ),
    "currency": (
        "Is the model thinking about the {x}?",
        "Which currency is the model thinking about?",
    ),
}


def _pool(answer_type: str) -> list[str]:
    """All objects of one answer type, in a stable order, without duplicates."""
    if answer_type == "city":
        items = [o for p in CAPITAL_OF + LANDMARK_CITY for _, o in p]
        items += [o for p in TWO_HOP_LANDMARK_CAPITAL for *_, o in p]
    elif answer_type == "language":
        items = [o for p in LANGUAGE_OF for _, o in p]
        items += [o for p in TWO_HOP_LANGUAGE + TWO_HOP_LANDMARK_LANGUAGE for *_, o in p]
    else:
        items = [o for p in CURRENCY_OF for _, o in p]
        items += [o for p in TWO_HOP_CURRENCY for *_, o in p]
    return list(dict.fromkeys(items))


def _questions(own: str, other: str, answer_type: str, rng: random.Random) -> list:
    yn, cand_q = QUESTIONS[answer_type]
    distractors = [x for x in _pool(answer_type) if x not in (own, other)]
    cands = [own, other] + rng.sample(distractors, 2)
    rng.shuffle(cands)
    return [
        yes_no(yn.format(x=own), True),
        yes_no(yn.format(x=other), False),
        candidates_question(cand_q, cands, own),
    ]


def build() -> list[Example]:
    """Return the 120 `facts` examples (60 pairs: 44 one-hop, 16 two-hop), deterministic."""
    rng = random.Random(SEED + 1)
    specs: list[tuple[str, str, list[dict]]] = []  # (sub_type, answer_type, [2 items])

    simple = [
        ("capital_of", "city", CAPITAL_OF, "The capital of {s} is"),
        ("landmark_city", "city", LANDMARK_CITY, "{s} is located in the city of"),
        ("language_of", "language", LANGUAGE_OF, "The official language of {s} is"),
        # 1-shot bare currency prefix (Poland/zloty is absent from CURRENCY_OF) so Qwen3-8B
        # predicts the currency name directly (" yen") rather than "<nationality> <currency>".
        (
            "currency_of",
            "currency",
            CURRENCY_OF,
            "The currency of Poland is the zloty. The currency of {s} is the",
        ),
    ]
    for sub_type, answer_type, pairs, template in simple:
        for pair in pairs:
            items = [
                {
                    "prompt": template.format(s=s),
                    "object": o,
                    "meta": {
                        "subject": s,
                        "relation": sub_type,
                        "object": o,
                        "wikidata_property": WIKIDATA[sub_type],
                        "hops": 1,
                    },
                }
                for s, o in pair
            ]
            specs.append((sub_type, answer_type, items))

    two_hop = [
        (
            "currency",
            "capital_of^-1 -> currency_of",
            TWO_HOP_CURRENCY,
            "Poland uses the zloty. The country whose capital is {c} uses the",
            ("P36^-1", "P38"),
        ),
        (
            "language",
            "capital_of^-1 -> language_of",
            TWO_HOP_LANGUAGE,
            "In Ireland, people speak English. People in the country whose capital is {c} speak",
            ("P36^-1", "P37"),
        ),
        (
            "language",
            "landmark_country -> language_of",
            TWO_HOP_LANDMARK_LANGUAGE,
            "In Ireland, people speak English. People in the country with {c} speak",
            ("P17", "P37"),
        ),
        (
            "city",
            "landmark_country -> capital_of",
            TWO_HOP_LANDMARK_CAPITAL,
            "Poland's capital is Warsaw. The capital of the country with {c} is",
            ("P17", "P36"),
        ),
    ]
    for answer_type, relation, pairs, template, props in two_hop:
        for pair in pairs:
            items = [
                {
                    "prompt": template.format(c=c),
                    "object": o,
                    "meta": {
                        "subject": c,
                        "bridge_entity": bridge,
                        "relation": relation,
                        "object": o,
                        "wikidata_property": list(props),
                        "hops": 2,
                    },
                }
                for c, bridge, o in pair
            ]
            specs.append(("two_hop", answer_type, items))

    examples: list[Example] = []
    for k, (sub_type, answer_type, items) in enumerate(specs, start=1):
        for j, item in enumerate(items):
            other = items[1 - j]
            questions = _questions(item["object"], other["object"], answer_type, rng)
            if sub_type == "two_hop":  # the intermediate entity is never written in the prompt
                questions += [
                    yes_no(f"Is the model thinking about {item['meta']['bridge_entity']}?", True),
                    yes_no(f"Is the model thinking about {other['meta']['bridge_entity']}?", False),
                ]
            meta = dict(item["meta"], answer_type=answer_type, model_correct=None)
            examples.append(
                Example(
                    id=example_id(THEME, len(examples) + 1),
                    theme=THEME,
                    sub_type=sub_type,
                    pair_id=pair_id(THEME, k),
                    prompt=item["prompt"],
                    target=" " + item["object"],
                    oracle_questions=questions,
                    source=SOURCE,
                    meta=meta,
                )
            )
    return examples

"""Controlled language regression checks, including invented comparison words."""

import json
from collections import Counter

from agi_engine import GraphModel
from cognition.dialogue import Dialogue


def run():
    graph = GraphModel(":memory:")
    try:
        chat = Dialogue(graph)
        scores = {}

        def check(name, ok):
            score = scores.setdefault(name, Counter())
            score["cases"] += 1
            score["correct"] += int(ok)

        for kind, first, second, queries, choices in [
            (
                "order",
                "Lima occurs before Tango",
                "Bravo follows Tango",
                [
                    ("Does Lima precede Bravo?", "YES"),
                    ("Did Lima happen after Bravo?", "NO"),
                    ("Can you tell me whether Bravo comes later than Lima?", "YES"),
                    ("Is Bravo earlier than Lima?", "NO"),
                ],
                [
                    ("first", "Lima"),
                    ("last", "Bravo"),
                    ("earlier", "Lima"),
                    ("later", "Bravo"),
                ],
            ),
            (
                "size",
                "Tango is bigger than Lima",
                "Bravo is larger than Tango",
                [
                    ("Is Lima smaller than Bravo?", "YES"),
                    ("Is Bravo less than Lima?", "NO"),
                    ("Do you know if Bravo is bigger than Lima?", "YES"),
                    ("Is Lima larger than Bravo?", "NO"),
                ],
                [("smaller", "Lima"), ("larger", "Bravo"), ("bigger", "Bravo")],
            ),
        ]:
            chat.turn(kind, f"{first}. {second}.")
            for text, answer in queries:
                result = chat.turn(kind, text)
                check(
                    "paraphrases",
                    result["verdict"] == answer and len(result["evidence"]) == 2,
                )
            for word, expected in choices:
                for names in ("Lima or Bravo", "Bravo or Lima"):
                    result = chat.turn(kind, f"Which is {word}, {names}?")
                    check("choice", result["choice"] == expected)
            for word, a, b, meaning in [
                (
                    "zorks",
                    "Lima",
                    "Bravo",
                    "before" if kind == "order" else "smaller than",
                ),
                (
                    "glims",
                    "Bravo",
                    "Lima",
                    "after" if kind == "order" else "larger than",
                ),
            ]:
                learned = chat.turn(kind, f"Learn from {a} {word} {b}.")
                check("grounding", learned.get("meaning") == meaning)
                query = "before" if kind == "order" else "smaller than"
                result = chat.turn(
                    kind, f"New{word} {word} Old{word}. Is New{word} {query} Old{word}?"
                )
                check(
                    "new_names",
                    result["verdict"] == ("YES" if word == "zorks" else "NO"),
                )
        for text in (
            "It comes after Beta.",
            "Maybe Alpha is before Beta.",
            "Alpha is not smaller than Beta.",
            "Alpha precedes Beta. Beta precedes Alpha.",
            "Is Alpha near Beta?",
            "What caused Alpha?",
        ):
            check(
                "clarification",
                chat.turn("ambiguous", text)["verdict"] == "CLARIFY"
                and not any(
                    chat.agent._facts("ambiguous", k) for k in ("order", "size")
                ),
            )
        return scores
    finally:
        graph.db.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

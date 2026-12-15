"""Generalization tests with shuffled evidence, unseen instances and exact arithmetic."""

import json
import random
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from agi_engine import GraphModel
from cognition.paths import check
from cognition.relational_rules import Rules
from cognition.research import Library


def transfer(seed=6421):
    rng = random.Random(seed)
    # Ground truth computed on generated inputs, independently of the rule search.
    operations = [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: Fraction(a, b),
        lambda a, b: min(a, b),
        lambda a, b: max(a, b),
    ]
    base = [(3, 8), (11, 2), (31, 7), (5, 12)]
    with TemporaryDirectory() as folder:
        db = str(Path(folder) / "transfer.db")
        graph = GraphModel(db)
        lib = Library(graph, "transfer")
        rules = Rules(lib)
        for i, (a, b) in enumerate(base):
            lib.store(
                str(i),
                [
                    f"Task{i} lists Input{i} as its record.",
                    f"The weight of Input{i} is {a}.",
                    f"The offset of Task{i} is {b}.",
                    f"The noise of Input{i} is {i + 42}.",
                ],
            )
        learned = []
        for k, compute in enumerate(operations):
            learned.append(
                rules.teach(
                    {
                        "name": f"rule_{chr(97 + k)}",
                        "examples": {
                            f"Task{i}": str(compute(a, b))
                            for i, (a, b) in enumerate(base[:3])
                        },
                        "checks": {"Task3": str(compute(*base[3]))},
                    }
                )
            )
        graph.db.close()
        graph = GraphModel(db)
        lib = Library(graph, "transfer")
        rules = Rules(lib)
        correct = 0
        failures = []
        calibration = [(6, 3), (8, 4), (13, 7), (4, 11)]
        for i, (a, b) in enumerate(calibration):
            lib.store(
                f"training{i}",
                [
                    f"The flight of Learner{i} is Craft{i}.",
                    f"The capacity of Learner{i} is {b}.",
                    f"The cargo of Craft{i} is {a}.",
                    f"The cargo of Learner{i} is 999.",
                ],
            )
        cold = []
        adapted = []
        first_pass = []
        for k, compute in enumerate(operations):
            key = chr(97 + k)
            lesson = {
                "name": "fresh_" + key,
                "examples": {
                    "Learner0": str(compute(6, 3)),
                    "Learner1": str(compute(8, 4)),
                },
                "checks": {"Learner2": str(compute(13, 7))},
            }
            cold.append(rules.teach(lesson)["status"])
            mapped = {**lesson, "name": "new_" + key, "reuse": "rule_" + key}
            outcome = rules.teach(mapped)
            first_pass.append(outcome["status"])
            if outcome["status"] == "ambiguous":
                mapped["examples"]["Learner3"] = str(compute(4, 11))
                outcome = rules.teach(mapped)
            adapted.append(outcome)
        graph.db.close()
        graph = GraphModel(db)
        lib = Library(graph, "transfer")
        rules = Rules(lib)
        for i in range(20):
            a, b = rng.randrange(-200, 200), rng.randrange(1, 100)
            items = [
                f"The flight of Pilot{i} is Jet{i}.",
                f"The capacity of Pilot{i} is {b}.",
                f"The cargo of Jet{i} is {a}.",
                f"The cargo of Pilot{i} is 999.",
            ]
            rng.shuffle(items)
            lib.store(f"target{i}", items)
            for k, compute in enumerate(operations):
                actual = rules.apply(f"new_{chr(97 + k)}", f"Pilot{i}")
                expected = str(compute(a, b))
                if actual["answer"] == expected and sum(map(len, actual["steps"])) == 3:
                    correct += 1
                else:
                    failures.append([k, i, actual, expected])
        graph.db.close()
        return {
            "correct": correct,
            "total": 120,
            "rules": learned,
            "from_scratch": cold,
            "reuse_two_examples": first_pass,
            "adapted": adapted,
            "failures": failures,
        }


def long_paths(seed=7623, model=None):
    rng = random.Random(seed)
    scores = {}
    failures = []
    for depth in range(3, 7):
        counts = {"total": 0, "verified": 0}
        for i in range(60):
            names = rng.sample([f"Entity{x}" for x in range(100)], depth + 1)
            roles = rng.sample(
                "star source engine relay dock fuel load room wing".split(), depth
            )
            docs = []
            gold = set()
            gap = rng.randrange(depth)
            expected = names[-1]
            for j, role in enumerate(roles):
                a, b = names[j : j + 2]
                docs.append(f"The noise of {a} is Other{j}.")
                if i % 3 == 1 and j == gap:
                    expected = "UNKNOWN"
                    break
                gold.add(len(docs))
                docs.append(
                    rng.choice(
                        [
                            f"{a}'s {role} is {b}.",
                            f"The {role} for {a} is {b}.",
                            f"{a} lists {b} as its {role}.",
                        ]
                    )
                )
                if i % 3 == 2 and j == gap:
                    gold.add(len(docs))
                    docs.append(f"The {role} of {a} is Rival{j}.")
                    expected = "CONFLICT"
                if i % 3 != 0 and j >= gap:
                    break
            # Keep evidence beyond a missing link as a distraction.
            if expected == "UNKNOWN":
                for j in range(gap + 1, depth):
                    docs.append(f"The {roles[j]} of {names[j]} is {names[j + 1]}.")
            passages = list(enumerate(docs))
            rng.shuffle(passages)
            q = rng.choice(
                [
                    "Find " + names[0] + "".join("'s " + r for r in roles) + ".",
                    "What is the "
                    + " of the ".join(reversed(roles))
                    + " of "
                    + names[0]
                    + "?",
                ]
            )
            ans, steps, status = check(q, passages)
            used = {s for t in steps for s in t["sources"]}
            counts["total"] += 1
            if ans == expected and used == gold:
                counts["verified"] += 1
            else:
                failures.append([q, ans, expected, status])
            if model is not None:
                proposal = model.answer(q, [s for _, s in passages])
                counts["proposal"] = counts.get("proposal", 0) + int(
                    proposal == expected
                )
        scores[depth] = counts
    return {"counts": scores, "failures": failures}


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ordered")
    args = cli.parse_args()
    model = None
    if args.ordered:
        from neural.ordered import load

        model = load(args.ordered)
    print(
        json.dumps(
            {"long_paths": long_paths(model=model), "transfer": transfer()}, indent=2
        )
    )

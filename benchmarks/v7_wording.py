"""Probe natural paraphrases after the core freeze, with all required facts supplied."""

import json

from agi_engine import GraphModel
from cognition.phrasing import taught
from cognition.research import Library


def evaluate():
    patterns = [
        "What is the office of the manager of {name}?",
        "Find {name}'s manager's office.",
        "Where does the manager of {name} work?",
        "Which office does {name}'s manager use?",
        "Can you tell me where the manager of {name} is based?",
    ]
    graph = GraphModel(":memory:")
    lib = Library(graph, "phrases")
    for i in range(13):
        lib.store(f"directory/{i}", [f"The manager of Branch{i} is Manager{i}."])
        lib.store(f"address/{i}", [f"The office of Manager{i} is Office{i}."])
        lib.store(f"other/{i}", [f"The office of Branch{i} is Site{i}."])

    def score(q, i):
        r = lib.ask(q)
        used = {e["origin"] for e in r["evidence"] if e["used"]}
        return r["answer"] == f"Office{i}" and used == {
            f"directory/{i}",
            f"address/{i}",
        }

    results = []
    for pattern in patterns:

        def run(pattern=pattern):
            return sum(
                score(pattern.replace("{name}", f"Branch{i}"), i) for i in range(10)
            )

        before = run()
        if pattern in patterns[2:]:
            taught(
                lib,
                {
                    "pattern": pattern,
                    "examples": {"Branch10": "Office10", "Branch11": "Office11"},
                    "checks": {"Branch12": "Office12"},
                },
            )
        results.append(
            {"pattern": pattern, "before": before, "after": run(), "cases": 10}
        )
    graph.db.close()
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))

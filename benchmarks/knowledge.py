"""Fictional data. Learn an unnamed two-edge relationship and test unseen names."""

import json

from agi_engine import GraphModel
from cognition.knowledge import Knowledge


def demo(k):
    rows = [
        ("Amber", "Studio One", "Harbor"),
        ("Birch", "Studio Two", "Valley"),
        ("Cloud", "Studio Three", "Forest"),
        ("Delta", "Studio Four", "Summit"),
    ]
    for work, studio, city in rows:
        k.record(studio, "produced", work, "credits")
        k.record(studio, "based in", city, "directory")
        k.record(work, "color", "blue", "catalog")
    examples = [
        ("Where is Amber's studio?", "Amber", "Harbor"),
        ("Which city produced Birch?", "Birch", "Valley"),
    ]
    checks = [("Where is Cloud's studio?", "Cloud", "Forest")]
    learned = k.learn("studio city", examples, checks)
    return {
        "learning": learned,
        "test": k.ask("Where is Delta's studio?"),
        "alternate": k.ask("Which city produced Delta?"),
    }


if __name__ == "__main__":
    graph = GraphModel(":memory:")
    try:
        print(json.dumps(demo(Knowledge(graph, "books")), indent=2))
    finally:
        graph.db.close()

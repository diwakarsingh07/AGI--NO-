"""Train on short sequences, score on much longer sequences from a reset."""

import argparse
import json
import random
from itertools import product

from agi_engine import GraphModel
from cognition.predictive_states import fit_machine, load_machine


def label(sequence):
    return "lit" if sequence.count("a") % 3 == 0 else "dark"


def dataset():
    train = {}
    for k in range(6):
        for symbols in product("ab", repeat=k):
            seq = "".join(symbols)
            train[seq] = label(seq)
    checks = {seq: label(seq) for seq in ["aaaaaa", "ababab", "baababba", "baaaaabbb"]}
    return {"source": "hidden-counter", "train": train, "check": checks}


def run():
    graph = GraphModel(":memory:")
    rng = random.Random(71)
    try:
        fit_machine(graph, "counter", dataset())
        machine = load_machine(graph, "counter")
        test = ["".join(rng.choices("ab", k=k)) for k in range(100, 300)]
        correct = sum(machine.predict(seq)["label"] == label(seq) for seq in test)
        return {"states": len(machine.labels), "correct": correct, "total": len(test)}
    finally:
        graph.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--example")
    args = parser.parse_args()
    if args.example:
        with open(args.example, "x") as stream:
            json.dump(dataset(), stream, indent=2)
    print(json.dumps(run()))

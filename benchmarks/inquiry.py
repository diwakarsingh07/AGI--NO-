"""Score neural predictions separately from verified decisions and active probes."""

import argparse
import itertools
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from agi_engine import GraphModel
from cognition.investigator import Investigator, file_probe
from neural.relations import load_relations, propose


def benchmark(model, depth, count=128):
    rng = random.Random(91 if depth == 4 else 92)
    totals = Counter()
    for _ in range(count):
        chain = [f"item{i}" for i in rng.sample(range(10000), depth + 1)]
        facts = list(itertools.pairwise(chain))
        rng.shuffle(facts)
        a, b = chain[1], chain[-2]
        first = propose(model, facts, (a, b))
        second = propose(model, facts, (b, a))
        totals["neural_correct"] += (first == "YES") + (second == "NO")
        totals["questions"] += 2
        totals["both"] += first == "YES" and second == "NO"
        totals["pairs"] += 1
        totals["unknown"] += (first == "UNKNOWN") + (second == "UNKNOWN")
    return dict(totals)


def mixed(model, seed=202612, learner=None):
    """Labels come from an independent consistency test over arbitrary DAGs."""
    from learning.verification import verify_order

    rng = random.Random(seed)
    totals = Counter()
    for index in range(256):
        names = rng.sample(list("ABCDEFGHIJKLMN"), 12)
        edges = [
            (a, b)
            for i, a in enumerate(names)
            for b in names[i + 1 :]
            if rng.random() < 0.16
        ]
        query = tuple(rng.sample(names, 2))
        expected = verify_order(edges, *query)
        got = propose(model, edges, query)
        if learner is not None and got != expected:
            scope = f"practice-{seed}-{index}"
            learner.teach(scope, "order", edges, "simulated DAG")
            result = learner.investigate(
                scope, f"Is {query[0]} before {query[1]}?", model
            )
            if result["verdict"] != expected:
                raise RuntimeError("Verifier disagreement")
            totals["corrections"] += result["corrected"]
        totals["questions"] += 1
        totals["neural_correct"] += got == expected
        totals[expected] += 1
        totals["incorrect_definite"] += got in ("YES", "NO") and got != expected
    return dict(totals)


def practice(agent, path, output):
    """Gather counterexamples on a separate split, never on the reporting benchmark."""
    from neural.replay import adapt

    practice_stats = mixed(load_relations(path), seed=7745, learner=agent)
    return {"practice": practice_stats, "update": adapt(agent, path, output)}


def demo(model):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        graph = GraphModel(str(root / "session.db"))
        session = Investigator(graph)
        try:
            for i, name in enumerate("ABCD", 1):
                (root / name).write_bytes(bytes(i * 10))
            probe = file_probe(root)
            for a, b in (("A", "B"), ("C", "D")):
                reading = probe(a, b)
                session.teach("box", "size", [reading[:2]], "stat")
            question = "Is A smaller than D?"
            before = session.investigate("box", question, model)
            after = session.investigate("box", question, model, probe, 1)
            graph.db.close()
            graph = GraphModel(str(root / "session.db"))
            session = Investigator(graph)
            remembered = session.investigate("box", question, model)
            (root / "B").write_bytes(bytes(35))
            change = probe("B", "C")
            session.teach("box", "size", [change[:2]], "stat")
            revised = session.investigate("box", question, model)
            return {
                "initial": before,
                "experiment": after,
                "after_restart": remembered,
                "after_revision": revised,
            }
        finally:
            graph.db.close()


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="relations.pt")
    args = parser.parse_args()
    model = load_relations(args.model)
    print(
        json.dumps(
            {
                "neural_interior": {n: benchmark(model, n) for n in (4, 6, 10, 16, 24)},
                "mixed": mixed(model),
                "measurement": demo(model),
            },
            indent=2,
        )
    )

"""Transfer a learned formula into a new measurement domain with shuffled fields."""

import json
import os
import random
import tempfile

from cognition.numeric import calculate, render, transfer
from learning.measured_rules import MeasuredRules


def read_samples():
    rng = random.Random(421)
    with tempfile.TemporaryFile() as file:
        rows = {}
        while len(rows) < 160:
            count, offset, size = (
                rng.randrange(1, 180),
                rng.randrange(300),
                rng.randrange(10, 400),
            )
            file.truncate(size)
            rows[(count, offset, size)] = len(os.pread(file.fileno(), count, offset))
    return list(rows.items())


def evaluate(learner):
    run, _ = learner.head()
    if run is None:
        raise ValueError("Run grow first")
    rows = read_samples()
    origin, rule = transfer(MeasuredRules(learner).library(run), rows[:16])
    if rule is None or any(calculate(rule, x) != y for x, y in rows[16:32]):
        return {"status": "no validated transfer"}
    return {
        "origin": origin,
        "binding_rows": 16,
        "validation_rows": 16,
        "formula": render(rule, ["requested", "position", "file_size"]),
        "correct": sum(calculate(rule, x) == y for x, y in rows[32:]),
        "total": 128,
    }


if __name__ == "__main__":
    import argparse

    from agi_engine import GraphModel
    from learning.improvement import Improvement

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="jarvis.sqlite3")
    graph = GraphModel(parser.parse_args().db)
    try:
        print(json.dumps(evaluate(Improvement(graph)), indent=2))
    finally:
        graph.db.close()

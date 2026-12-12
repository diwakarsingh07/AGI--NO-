"""V5 hidden-limit regression. A supplied V4 database is opened read-only."""

import argparse
import json
import random
import sqlite3
import tempfile
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.dynamics import jobs
from cognition.dynamics import Dynamics
from learning.revision import audit


def run(source=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "sandbox.db")
        if source is not None:
            origin = sqlite3.connect(
                Path(source).resolve().as_uri() + "?mode=ro", uri=True
            )
            dest = sqlite3.connect(path)
            try:
                origin.backup(dest)
            finally:
                dest.close()
                origin.close()
        graph = GraphModel(path)
        try:
            lab = Dynamics(graph)
            if source is None:
                lab.learn(
                    "trial_queue", ["waiting", "submitted", "workers"], jobs, prior=None
                )

            def limited(s, a, b):
                return min(100, jobs(s, a, b))

            before = lab.rollout("trial_queue", 90, [[30, 0]])[-1]
            correction = audit(lab, "trial_queue", "v5_buffer", limited)
            if correction["status"] != "revised":
                return correction
            graph.db.close()
            graph = GraphModel(path)
            lab = Dynamics(graph)
            after = lab.rollout("v5_buffer", 90, [[30, 0]])[-1]
            rng = random.Random(9103)
            correct = original = 0
            for _ in range(40):
                s = rng.randrange(101)
                actions = [[rng.randrange(401), rng.randrange(401)] for _ in range(12)]
                trajectory = [s]
                for a, b in actions:
                    trajectory.append(limited(trajectory[-1], a, b))
                for name in ("trial_queue", "v5_buffer"):
                    predicted = lab.rollout(name, s, actions)
                    hits = sum(a == b for a, b in zip(predicted[1:], trajectory[1:]))
                    if name == "trial_queue":
                        original += hits
                    else:
                        correct += hits
            return {
                "revision": correction,
                "old_prediction": before,
                "after_restart": after,
                "actual": limited(90, 30, 0),
                "steps": 480,
                "old_correct": original,
                "revised_correct": correct,
            }
        finally:
            graph.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Optional V4 database with trial_queue")
    print(json.dumps(run(parser.parse_args().source), indent=2))

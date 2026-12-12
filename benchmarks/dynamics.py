"""Learn from resettable physical file operations and in-memory job queues."""

import json
import random
import tempfile
from collections import deque
from pathlib import Path

from cognition.dynamics import Dynamics


def jobs(waiting, submitted, workers):
    queue = deque(range(waiting))
    queue.extend(range(submitted))
    for _ in range(workers):
        if not queue:
            break
        queue.popleft()
    return len(queue)


def delayed(waiting, workers, submitted):
    # A different scheduling policy. New jobs are eligible only next tick.
    queue = deque(range(waiting))
    for _ in range(workers):
        if not queue:
            break
        queue.popleft()
    queue.extend(range(submitted))
    return len(queue)


def unread(pending, requested, appended):
    with tempfile.TemporaryFile() as stream:
        stream.write(bytes(pending))
        stream.write(bytes(appended))
        stream.seek(0)
        stream.read(requested)
        return len(stream.read())


def follow_file(start, actions):
    """Keep one actual file and one read cursor throughout the trajectory."""
    observed = [start]
    with tempfile.TemporaryFile() as stream:
        stream.write(bytes(start))
        offset = 0
        for requested, appended in actions:
            stream.seek(0, 2)
            stream.write(bytes(appended))
            end = stream.tell()
            stream.seek(offset)
            stream.read(requested)
            offset = stream.tell()
            observed.append(end - offset)
    return observed


def evaluate(lab, name, measure, seed=73):
    """New input range. No teacher forcing between successive predictions."""
    rng = random.Random(seed)
    exact = steps = 0
    for _ in range(32):
        state = rng.randint(40, 100)
        actions = [(rng.randint(36, 120), rng.randint(36, 120)) for _ in range(12)]
        predicted = lab.rollout(name, state, actions)
        if measure is unread:
            observed = follow_file(state, actions)
        else:
            observed = [state]
            for action in actions:
                observed.append(measure(observed[-1], *action))
        steps += sum(x == y for x, y in zip(predicted[1:], observed[1:]))
        exact += predicted == observed
    return {
        "correct_steps": steps,
        "total_steps": 384,
        "exact_paths": exact,
        "paths": 32,
    }


def run(graph, prefix="trial"):
    lab = Dynamics(graph)
    source = prefix + "_queue"
    tests = [
        (source, ["waiting", "submitted", "workers"], jobs, None),
        (prefix + "_cold", ["unread", "requested", "appended"], unread, None),
        (prefix + "_transfer", ["unread", "requested", "appended"], unread, source),
        (prefix + "_changed", ["waiting", "workers", "submitted"], delayed, source),
    ]
    results = {}
    for name, labels, fn, prior in tests:
        result = lab.learn(name, labels, fn, prior=prior)
        result["probes_used"] = [
            x for x in result.pop("observations") if x[0] == "probe"
        ]
        if result["accepted"]:
            result["test"] = evaluate(lab, name, fn)
        results[name] = result
    target = prefix + "_transfer"
    if results[target]["accepted"]:
        path = lab.plan(target, 50, 0, [(12, 2), (7, 4), (0, 6)])
        if path is not None:
            observed = follow_file(50, path)
            results["plan"] = {
                "actions": path,
                "predicted": lab.rollout(target, 50, path),
                "observed": observed,
                "goal_met": observed[-1] == 0,
            }
    return results


if __name__ == "__main__":
    from agi_engine import GraphModel

    with tempfile.TemporaryDirectory() as tmp:
        graph = GraphModel(str(Path(tmp) / "demo.db"))
        try:
            print(json.dumps(run(graph), indent=2))
        finally:
            graph.db.close()

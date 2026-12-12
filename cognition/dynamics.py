"""Active discovery of deterministic integer transitions with two control inputs."""

import json
import random
from collections import Counter, deque
from functools import lru_cache
from itertools import product

from cognition.numeric import OPERATORS, calculate, remap, render


def points(seed, count, low, high):
    return random.Random(seed).sample(list(product(range(low, high), repeat=3)), count)


# Include boundaries at which clipping, addition and subtraction diverge.
POOL = tuple(product((0, 2, 7), repeat=3)) + tuple(points(93, 16, 8, 15))
CHECK = ((1, 9, 3), (3, 1, 9), (9, 3, 1), (0, 0, 1), (0, 1, 0), (1, 0, 0)) + tuple(
    points(84, 6, 15, 24)
)


def signature(tree):
    return tuple(calculate(tree, x) for x in POOL)


@lru_cache(maxsize=1)
def expressions():
    """Cheapest tree per probe signature. Equivalence here is only empirical."""
    layers = [[] for _ in range(4)]
    bank = {}

    def add(vector, tree, cost):
        if vector not in bank:
            bank[vector] = tree
            layers[cost].append(vector)

    for leaf in (0, 1, 2, "zero"):
        add(signature(leaf), leaf, 0)
    for cost in range(1, 4):
        for i in range(cost):
            j = cost - i - 1
            for a in layers[i]:
                for b in layers[j]:
                    for op in ("add", "subtract", "minimum", "maximum"):
                        if op != "subtract" and (i > j or (i == j and a > b)):
                            continue
                        add(
                            tuple(map(OPERATORS[op], a, b)),
                            (op, bank[a], bank[b]),
                            cost,
                        )
    return tuple(bank.items())


def valid(value):
    return type(value) is int and 0 <= value <= 10**9


def identify(candidates, seen, observe, budget):
    """Greedy experiment design under a uniform prior over distinct behaviors."""
    viable = [(v, t) for v, t in candidates if all(v[k] == y for k, y in seen.items())]
    while viable and (len(viable) > 1 or not seen):
        if len(seen) >= budget:
            return None, "budget"

        def collision(i, rows=viable):
            counts = Counter(v[i] for v, _ in rows)
            return sum(n * n for n in counts.values())

        # Minimize expected surviving hypotheses. Ties favor a low-cost probe.
        i = min(
            (k for k in range(len(POOL)) if k not in seen),
            key=lambda k: (collision(k), sum(POOL[k]), k),
        )
        seen[i] = observe(POOL[i])
        viable = [(v, t) for v, t in viable if v[i] == seen[i]]
    return (viable[0][1], "fit") if viable else (None, "mismatch")


AUTO = object()


class Dynamics:
    def __init__(self, graph):
        self.graph = graph
        self.db = graph.db
        self.db.execute("""CREATE TABLE IF NOT EXISTS dynamics(
            name TEXT PRIMARY KEY, fields TEXT NOT NULL, tree TEXT NOT NULL,
            evidence TEXT NOT NULL, origin TEXT REFERENCES dynamics(name))""")

    def read(self, name):
        row = self.db.execute(
            "SELECT tree FROM dynamics WHERE name=?", (name,)
        ).fetchone()
        if not row:
            raise ValueError("Unknown dynamics model")
        return json.loads(row[0])

    def learn(self, name, fields, experiment, *, prior=AUTO, budget=10):
        """experiment(state, u, v) must reset its own state for each call."""
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(fields, (list, tuple))
            or len(fields) != 3
            or not all(isinstance(f, str) and f.strip() for f in fields)
            or len(set(fields)) != 3
            or type(budget) is not int
            or not 1 <= budget <= len(POOL)
        ):
            raise ValueError(
                "Supply a name, three distinct labels and a valid probe budget"
            )
        if self.db.execute("SELECT 1 FROM dynamics WHERE name=?", (name,)).fetchone():
            raise ValueError("Use a fresh model name")
        seen, log = {}, []

        def measure(x, stage="probe"):
            y = experiment(*x)
            if not valid(y):
                raise ValueError("Expect an integer measurement in 0..10^9")
            log.append((stage, x, y))
            return y

        tree, origin, rejection = None, None, None
        if prior is AUTO:
            sources = [
                row[0]
                for row in self.db.execute(
                    # Small V4 probes cannot distinguish hidden constants. Require
                    # an explicit prior to transfer an audited correction.
                    """SELECT name FROM dynamics WHERE instr(tree, '"constant"')=0
                       ORDER BY rowid DESC LIMIT 16"""
                )
            ]
        else:
            sources = [] if prior is None else [prior]
        if sources:
            candidates = {}
            owners = {}
            for source in sources:
                template = self.read(source)
                for order in ((0, 1, 2), (0, 2, 1)):
                    variant = remap(template, order)
                    vector = signature(variant)
                    candidates.setdefault(vector, variant)
                    owners.setdefault(vector, source)
            tree, status = identify(candidates.items(), seen, measure, budget)
            if tree is not None:
                origin = owners[signature(tree)]
            else:
                rejection = status

        def passes(candidate, checks):
            return all(
                calculate(candidate, x) == measure(x, "validation") for x in checks
            )

        # Both routes get the same validation. If transfer fails there, a
        # replacement must also pass a fresh split it has never encountered.
        checks = CHECK
        if origin and not passes(tree, CHECK):
            tree, origin, rejection = None, None, "validation"
            checks = tuple(points(661, len(CHECK), 24, 35))
        if tree is None:
            tree, status = identify(expressions(), seen, measure, budget)
            if tree is not None and (
                not passes(tree, checks)
                or any(calculate(tree, x) != y for _, x, y in log)
            ):
                tree, status = None, "validation"
        result = {
            "name": name,
            "accepted": tree is not None,
            "status": status,
            "probes": len(seen),
            "calls": len(log),
            "rejected_prior": rejection,
            "reused_from": origin if tree is not None else None,
            "observations": log,
        }
        if tree is None:
            return result
        result["formula"] = render(tree, fields)
        with self.db:
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO dynamics VALUES(?,?,?,?,?)",
                (name, json.dumps(fields), json.dumps(tree), json.dumps(log), origin),
            ).rowcount
            if not inserted:
                raise ValueError("Use a fresh model name")
            event = self.graph._append(
                name,
                result["formula"],
                source="transition trials",
                context=json.dumps(fields),
                kind="dynamics",
                reason=f"passed {len(CHECK)} validation probes",
                verified=True,
            )
        self.graph.working.append(event)
        return result

    @staticmethod
    def step(tree, state, action):
        if (
            not valid(state)
            or not isinstance(action, (list, tuple))
            or len(action) != 2
            or not all(map(valid, action))
        ):
            raise ValueError("Use a state and two controls in 0..10^9")
        value = calculate(tree, (state, *action))
        if not valid(value):
            raise ValueError("Forecast outside the supported state range")
        return value

    def rollout(self, name, state, actions):
        tree = self.read(name)
        if (
            not valid(state)
            or not isinstance(actions, (list, tuple))
            or len(actions) > 256
        ):
            raise ValueError("Supply a valid state and up to 256 actions")
        path = [state]
        for action in actions:
            path.append(self.step(tree, path[-1], action))
        return path

    def plan(self, name, state, goal, actions, horizon=8):
        """Breadth-first search over predicted states. Never executes real actions."""
        tree = self.read(name)
        if (
            not valid(state)
            or not valid(goal)
            or type(horizon) is not int
            or not 0 <= horizon <= 32
            or not isinstance(actions, (list, tuple))
            or not 1 <= len(actions) <= 16
        ):
            raise ValueError("Invalid endpoints, horizon or action list")
        queue, seen = deque([(state, [])]), {state}
        while queue:
            here, path = queue.popleft()
            if here == goal:
                return path
            if len(path) == horizon:
                continue
            for action in actions:
                nxt = self.step(tree, here, action)
                if nxt not in seen:
                    if len(seen) >= 4096:
                        raise ValueError("Planner state budget exceeded")
                    seen.add(nxt)
                    queue.append((nxt, path + [action]))
        return None

"""Challenge a stored transition and save a separately validated correction."""

import json
import random
from itertools import product

from cognition.dynamics import valid
from cognition.numeric import calculate, render


def audit(lab, parent, name, experiment, *, maximum=256):
    """Resettable experiment only. Each input can reach maximum independently."""
    if type(maximum) is not int or not 8 <= maximum <= 65536:
        raise ValueError("Use a maximum input between 8 and 65536")
    if (
        not isinstance(name, str)
        or not name.strip()
        or lab.db.execute("SELECT 1 FROM dynamics WHERE name=?", (name,)).fetchone()
    ):
        raise ValueError("Use a fresh nonempty model name")
    base = lab.read(parent)
    fields = json.loads(
        lab.db.execute(
            "SELECT fields FROM dynamics WHERE name=?", (parent,)
        ).fetchone()[0]
    )
    log = []

    def probe(stage, x):
        y = experiment(*x)
        if not valid(y):
            raise ValueError("Expected a bounded nonnegative integer observation")
        log.append((stage, x, y))
        return y

    def outcome(status, **info):
        return {"status": status, "calls": len(log), "parent": parent, **info}

    levels = [0, 1]
    while levels[-1] < maximum:
        levels.append(min(2 * levels[-1], maximum))
    probes = [(0, 0, 0)] + [
        tuple(scale * i for i in direction)
        for scale in levels[1:]
        for direction in product((0, 1), repeat=3)
        if any(direction)
    ]
    candidates = None
    first = None
    for x in probes:
        expected = calculate(base, x)
        actual = probe("challenge", x)
        if candidates is None:
            if expected == actual:
                continue
            first = {"input": x, "predicted": expected, "observed": actual}
            bound = "minimum" if actual < expected else "maximum"
            candidates = [
                (bound, base, {"constant": actual}),
                ("add", base, {"constant": actual - expected}),
            ]
            candidates = [
                t for t in candidates if all(calculate(t, u) == y for _, u, y in log)
            ]
        else:
            candidates = [t for t in candidates if calculate(t, x) == actual]
        if not candidates:
            return outcome("unsupported", counterexample=first)
    if candidates is None:
        return outcome("no_mismatch")
    if len(candidates) != 1:
        return outcome("ambiguous", counterexample=first)
    tree = candidates[0]
    # Check thresholds on every axis and test unseen mixtures independently.
    boundary = first["observed"]
    checks = [
        tuple(value if i == axis else 0 for i in range(3))
        for axis in range(3)
        for value in (boundary - 1, boundary, boundary + 1)
        if 0 <= value <= maximum
    ]
    rng = random.Random(521)
    used = set(probes)
    while len(checks) < 50:
        checks.append(tuple(rng.randrange(maximum + 1) for _ in range(3)))
    for x in checks:
        if x in used:
            continue
        used.add(x)
        if calculate(tree, x) != probe("validation", x):
            return outcome("failed_validation", counterexample=first)
    if len(used) - len(probes) < 32:
        return outcome("insufficient_validation", counterexample=first)
    formula = render(tree, fields)
    with lab.db:
        inserted = lab.db.execute(
            "INSERT OR IGNORE INTO dynamics VALUES(?,?,?,?,?)",
            (name, json.dumps(fields), json.dumps(tree), json.dumps(log), parent),
        ).rowcount
        if not inserted:
            raise ValueError("Model already exists")
        event = lab.graph._append(
            name,
            formula,
            source="bounded transition audit",
            context=json.dumps(first),
            kind="revision",
            reason=f"Revised {parent}",
            verified=True,
        )
    lab.graph.working.append(event)
    return outcome(
        "revised",
        counterexample=first,
        formula=formula,
        name=name,
        validation_count=len(used) - len(probes),
    )

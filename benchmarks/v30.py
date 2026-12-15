"""Reproducible tests of transfer, interventions, language and planning."""

import json
from pathlib import Path
from random import Random

from agi_engine import GraphModel
from benchmarks.v30_local import run as local_transfer
from cognition.experiment_lab import Lab
from cognition.mechanisms import InconsistentEvidence, World, pack, records

ROOT = Path(__file__).resolve().parents[1] / "examples/v30"


def score(report, name, guess, actual):
    d = report.setdefault(name, {"correct": 0, "wrong": 0, "abstained": 0})
    d[
        "abstained" if guess == "UNKNOWN" else "correct" if guess == actual else "wrong"
    ] += 1


def task(parents, table, node):
    """Generate labels independently of World and the CLI simulator."""

    def oracle(x, z):
        assert not z
        i = sum(x[k] * 2**j for j, k in enumerate(parents))
        return {node: (table >> i) & 1}

    return oracle


def transfer(rng, count):
    result = {}
    fields = ["a", "b", "c", "d"]
    names = ["sun", "soil", "wind"]
    refuted = 0
    for _ in range(count):
        base = rng.choice([1, 2, 4, 6, 7, 8, 9, 11, 13, 14])
        source = World(names, ["crop"], 2)
        source.investigate(task(names[:2], base, "crop"), 8)
        key = source.explain()["crop"]["concept"]
        parents = rng.sample(fields, 3)
        ids = rng.sample(range(16), 16)
        pool = {("y", i) for i in ids[:10]}
        # Different output prevalence guarantees the changed function isn't
        # another permutation of the imported one.
        changed = rng.choice(
            [i for i in range(16) if i.bit_count() != base.bit_count()]
        )
        for name, width, table in [
            ("shared", 2, base),
            ("changed", 2, changed),
            ("outside", 3, 128),
        ]:
            oracle = task(parents[:width], table, "y")
            for method in ["random", "active", "import", "wide"]:
                w = World(
                    fields,
                    ["y"],
                    2,
                    {"y": key} if method in ("import", "wide") else {},
                    ceiling=3 if method == "wide" else 2,
                )
                rejected = False
                for budget in (2, 4, 6):
                    if not rejected:
                        try:
                            if method == "random":
                                for idx in ids[budget - 2 : budget]:
                                    x = records(fields, idx)
                                    w.observe(x, {}, oracle(x, {}))
                            else:
                                w.investigate(oracle, 2, pool)
                        except InconsistentEvidence:
                            if name != "outside":
                                raise
                            rejected = True
                    assert all(
                        pack(x[k] for k in fields) in ids[:10] for x, _, _ in w.events
                    )
                    for i in ids[10:]:
                        x = records(fields, i)
                        gold = oracle(x, {})["y"]
                        p = (
                            w.predict(x)
                            if not rejected
                            else {
                                "local": {"y": "UNKNOWN"},
                                "conditional_on_import": "refuted",
                            }
                        )
                        score(
                            result, f"{name}/{budget}/{method}", p["local"]["y"], gold
                        )
                        if method == "import":
                            hint = p["conditional_on_import"]
                            score(
                                result,
                                f"{name}/{budget}/conditional",
                                hint["y"] if isinstance(hint, dict) else "UNKNOWN",
                                gold,
                            )
                if name == "changed" and method == "import" and not w.borrowed("y"):
                    refuted += 1
    return {"changed_imports_refuted_by_six": refuted, "scores": result}


def systems(rng, count):
    scores = {}
    used = []
    cl = ["x", "y", "z"]
    nodes = ["u", "v", "w"]
    recovered = optimal = 0
    for _ in range(count):
        # Arbitrary ternary gate followed by two mechanisms with intermediate causes.
        tables = [rng.randrange(256) for _ in nodes]

        def oracle(x, z, tables=tables):
            a, b, c = x["x"], x["y"], x["z"]
            u = z.get("u", (tables[0] >> (a + 2 * b + 4 * c)) & 1)
            v = z.get("v", (tables[1] >> (b + 2 * c + 4 * u)) & 1)
            w = z.get("w", (tables[2] >> (u + 2 * v + 4 * a)) & 1)
            return {"u": u, "v": v, "w": w}

        w = World(cl, nodes, 1, ceiling=3)
        passive = World(cl, nodes, 1, ceiling=3)
        states = [records(cl, i) for i in range(8)]
        for x in states:
            passive.observe(x, {}, oracle(x, {}))
        single = World(cl, nodes, 1, ceiling=3)
        single.investigate(oracle, 8, joint=False)
        w.investigate(oracle, 8)
        for label, model in [
            ("passive8", passive),
            ("single8", single),
            ("active8", w),
            ("active_final", w),
        ]:
            if label == "active_final":
                w.investigate(oracle, 80)
                used.append(len(w.events))
            # Non-prefix clamp on v alone is excluded from the acquisition policy.
            assert all(set(z) != {"v"} for _, z, _ in model.events)
            for x in states:
                for b in (0, 1):
                    force = {"v": b}
                    gold = oracle(x, force)["w"]
                    score(scores, label, model.predict(x, force)["local"]["w"], gold)
                diff = oracle(x, {"u": 1})["w"] - oracle(x, {"u": 0})["w"]
                est = model.effect(x, "u", "w")["possible_deltas"]
                score(
                    scores,
                    label + "_effect",
                    est[0] if len(est) == 1 else "UNKNOWN",
                    diff,
                )
        recovered += all(v.bit_count() == 1 for v in w.live.values())
        start = rng.choice(states)
        goal = rng.randrange(2)
        plan = w.plan(start, {"w": goal})
        wins = [
            sum(start[j] != x[j] for j in cl)
            for x in states
            if oracle(x, {})["w"] == goal
        ]
        optimal += int(
            (not wins and plan["status"] == "unreachable")
            or (
                bool(wins)
                and plan["status"] == "robust"
                and len(plan["change"]) == min(wins)
                and oracle(plan["inputs"], {})["w"] == goal
            )
        )
    return {
        "identified": recovered,
        "optimal_or_unreachable": optimal,
        "probes": sum(used),
        "maximum": max(used),
        "scores": scores,
    }


def language():
    g = GraphModel(":memory:")
    try:
        lab = Lab(g.db, "garden")
        lab.commit(json.loads((ROOT / "garden.json").read_text()))
        rows = []
        for text, gold in [
            ("With light on and with water on, will growth happen?", "YES"),
            ("With water off, will growth happen?", "NO"),
            (
                "Will bloom happen, with light on and with shade off and with water on?",
                "YES",
            ),
            ("With shade on, is bloom absent?", "YES"),
            (
                "With light on and with water on, hold growth low and will bloom happen?",
                "NO",
            ),
            ("With light on, will growth happen?", "UNKNOWN"),
            ("With light on and with light off, will growth happen?", "UNKNOWN"),
            ("With shade off, is growth absent?", "UNKNOWN"),
            (
                "Will growth happen and is bloom absent, with shade on and with water on and with light on?",
                "YES",
            ),
            ("With water off, does growth occur?", "NO"),
            ("If shade is on, will bloom happen?", "NO"),
            ("Without water, is growth absent?", "YES"),
        ]:
            r = lab.query({"task": "ask", "text": text})
            rows.append(
                {
                    "text": text,
                    "expected": gold,
                    "answer": r.get("answer", "UNKNOWN"),
                    "status": r["status"],
                }
            )
        return rows
    finally:
        g.db.close()


def run(seed=718932, count=100):
    rng = Random(seed)
    return {
        "seed": seed,
        "worlds_per_suite": count,
        "transfer": transfer(rng, count),
        "systems": systems(rng, count),
        "language": language(),
        "local_transfer": local_transfer(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

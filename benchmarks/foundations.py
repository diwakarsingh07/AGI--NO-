"""Independent, resettable switch simulator. Only the evaluator sees its wiring."""
import random

from agi_engine import GraphModel
from learning.discovery import Discovery


def intervene(state, wiring):
    # Controls and interventions are evaluated on independent copies.
    bits = list(state)
    if wiring is not None:
        target, guard = wiring
        if guard is None or bits[guard] == "1":
            bits[target] = "1"
    return "".join(bits)


def discover(lab, domain, action, wiring, transfer):
    probes = set()
    for _ in range(17):
        report = lab.inspect(domain, action, transfer)
        if report["status"] != "ambiguous":
            return report, probes
        state = report["probe"]
        if state in probes:
            raise RuntimeError("Probe repeated without reducing ambiguity")
        probes.add(state)
        lab.observe(domain, action, state, intervene(state, None), intervene(state, wiring),
                    "switch-simulator", version=report["version"])
    raise RuntimeError("Probe budget exhausted")


def run(seed=42, transfer=True):
    rng = random.Random(seed)
    graph = GraphModel(":memory:")
    try:
        return evaluate(Discovery(graph), rng, transfer)
    finally:
        graph.db.close()


def evaluate(lab, rng, transfer):
    stats = dict(probes=0, correct=0, unseen=0, goals=0, reached=0)
    for i in range(10):
        domain = f"panel-{i}"
        fields = [f"sensor-{rng.randrange(100000)}-{j}" for j in range(4)]
        lab.register(domain, fields)
        order = rng.sample(range(4), 4)
        controls = rng.sample(range(100), 4)
        wiring = {f"switch-{controls[j]}":(target, order[j-1] if j else None)
                  for j,target in enumerate(order)}
        for action, config in wiring.items():
            report, probes = discover(lab, domain, action, config, transfer)
            if report["status"] != "identified":
                raise RuntimeError("Unresolved switch")
            if i < 3:
                continue
            stats["probes"] += len(probes)
            for n in range(16):
                state = format(n, "04b")
                if state in probes:
                    continue
                predicted = lab.predict(domain, action, state)
                stats["unseen"] += 1
                stats["correct"] += predicted == intervene(state, config)
        if i >= 3:
            stats["goals"] += 1
            state = "0000"
            route = lab.plan(domain, state, "1111")
            for step in route["steps"] or []:
                state = intervene(state, wiring[step["action"]])
                if state != step["expected"]:
                    raise RuntimeError("Plan prediction mismatch")
            stats["reached"] += state == "1111"
    return stats


def compare(seeds):
    from collections import Counter
    totals = {}
    for label, transfer in (("uniform", False), ("adaptive", True)):
        summary = Counter()
        for seed in seeds:
            summary.update(run(seed, transfer))
        totals[label] = dict(summary)
    return totals


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Specify at least one seed")
    print(json.dumps(compare(range(args.seeds)), indent=2))

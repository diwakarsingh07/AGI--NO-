"""Hidden test rows are scored only after a program has been frozen."""

import argparse
import json
import random
from collections import Counter
from itertools import product

from agi_engine import GraphModel
from cognition.synthesis import synthesize
from learning.discovery import consistent_rules
from learning.programs import Programs


def split(seed, task):
    """Use independent simulator code for the expected states."""
    rng = random.Random(f"{task}-{seed}")
    fields = [f"s{i}" for i in range(6)]
    a, b, c, d, e, f = rng.sample(range(6), 6)
    rows = []
    truth = rng.getrandbits(16) if task == "stress" else None
    for bits in product("01", repeat=6):
        state = "".join(bits)
        out = list(bits)
        if task == "stress":
            index = int("".join(bits[i] for i in (a, b, c, d)), 2)
            out[f] = str((truth >> index) & 1)
        elif task == "history":
            previous = format(rng.randrange(64), "06b")
            state = previous + "/" + state
            out[f] = str(int(previous[b] != bits[a]))
        else:
            active = sum(int(bits[i]) for i in (a, b, c)) % 2
            if task == "compound":
                active = active and int(bits[d])
            out[f] = str(active)
            out[e] = str(1 - active)
        rows.append([state, "".join(out)])
    rng.shuffle(rows)
    return {
        "fields": fields,
        "source": f"{task}-{seed}",
        "train": rows[:32],
        "check": rows[32:48],
    }, rows[48:]


def fit_fresh(data, cost):
    model, stats = synthesize(data["train"], max_cost=cost)
    if any(model.predict(x) != y for x, y in data["check"]):
        raise ValueError("Check failed")
    return stats


def evaluate(seed):
    graph = GraphModel(":memory:")
    lab = Programs(graph)
    scores = {}
    try:
        for task in ("parity", "compound", "history", "stress"):
            data, test = split(seed, task)
            # The earlier class sees only the present frame.
            old = consistent_rules(
                6, tuple((s.split("/")[-1], y) for s, y in data["train"])
            )
            score = {"old_fits": len(old), "test": len(test), "correct": 0}
            scores[task] = score
            if task == "stress":
                for train_size in (32, 44):
                    # The same 16 test rows stay sealed. The 44-row run leaves four check rows.
                    pool = data["train"] + data["check"]
                    candidate = dict(
                        data, train=pool[:train_size], check=pool[train_size:]
                    )
                    try:
                        lab.fit("projection", task, candidate, factor=True)
                    except ValueError:
                        score[f"factor_{train_size}"] = None
                    else:
                        score[f"factor_{train_size}"] = sum(
                            lab.forecast("projection", task, x)["predicted"] == y
                            for x, y in test
                        )
            if task == "compound":
                try:
                    fit_fresh(data, 3)
                except ValueError:
                    score["cold_fit"] = False
                else:
                    score["cold_fit"] = True
                try:
                    cold = fit_fresh(data, 4)
                    score["deeper_attempts"] = cold["attempts"]
                except ValueError:
                    score["deeper_attempts"] = None
            try:
                report = lab.fit(
                    task, task, data, max_cost=3, transfer=(task == "compound")
                )
            except ValueError as error:
                score["rejected"] = str(error)
                continue
            score["attempts"] = report["attempts"]
            score["reused"] = report["reused_features"]
            score["depth"] = report["depth"]
            for state, actual in test:
                forecast = lab.forecast(task, task, state)
                score["correct"] += forecast["predicted"] == actual
        return scores
    finally:
        graph.db.close()


def summary(count):
    results = {}
    for seed in range(count):
        for name, row in evaluate(seed).items():
            stats = results.setdefault(name, Counter())
            stats["cases"] += 1
            stats["legacy_fit"] += int(row["old_fits"] > 0)
            stats["accepted"] += int("rejected" not in row)
            stats["test_rows"] += row["test"]
            stats["correct"] += row["correct"]
            stats["abstained"] += row["test"] if "rejected" in row else 0
            if name == "stress":
                for size in (32, 44):
                    hit = row[f"factor_{size}"]
                    stats[f"projection_{size}_accepted"] += int(hit is not None)
                    stats[f"projection_{size}_correct"] += hit or 0
            if name == "compound":
                stats["fresh_fit_cost3"] += int(row["cold_fit"])
                stats["fresh_fit_cost4"] += int(row["deeper_attempts"] is not None)
                stats["using_import"] += int(row.get("reused", 0) > 0)
                if row["deeper_attempts"] and "attempts" in row:
                    stats["cost4_fresh_attempts"] += row["deeper_attempts"]
                    stats["cost3_transfer_attempts"] += row["attempts"]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--example", help="Write one training/check split as JSON")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Use a positive seed count")
    if args.example:
        with open(args.example, "x") as stream:
            json.dump(split(0, "parity")[0], stream, indent=2)
    print(json.dumps(summary(args.seeds), indent=2))

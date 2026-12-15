"""Paired V7 evaluations. Uses synthetic sources only and never fetches live pages."""

import argparse
import hashlib
import json
import math
import random
import resource
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.dossiers import build, fingerprint, validate
from cognition.evidence import Index
from cognition.paths import check
from cognition.research import Library
from cognition.vector_store import Vectors, fuse


def reversal():
    for i in range(30):
        a, b, c, d, e = [
            word + str(i) for word in ("Atlas", "Birch", "Cedar", "Dune", "Elm")
        ]
        docs = [
            f"The manager of {a} is {b}.",
            f"The office of {b} is {c}.",
            f"The office of {a} is {d}.",
            f"The manager of {d} is {e}.",
        ]
        random.Random(i).shuffle(docs)
        yield f"What is the office of the manager of {a}?", docs, c
        yield f"What is the manager of the office of {a}?", docs, e


def paired_predictions():
    import torch

    from neural import ordered, selector

    torch.set_num_threads(1)
    items = list(reversal())
    inputs = [(q, d) for q, d, _ in items]

    def score(pred):
        hits = [y == gold for y, (_, _, gold) in zip(pred, items, strict=True)]
        return {
            "correct": sum(hits),
            "both": sum(a and b for a, b in zip(hits[::2], hits[1::2])),
        }

    results = {"legacy": score(selector.select(selector.train(), inputs))}
    for seed in range(121, 126):
        net = ordered.train(seed)
        results[str(seed)] = score([net.answer(q, d) for q, d in inputs])
    return results


def evaluate(split, ordered=None, encoder=None):
    validate()
    docs, cases = build(split)
    idx = Index(docs)
    rows = []
    vectors = None
    if encoder:
        vectors = Vectors.local(idx.db, idx.scope, encoder)
        vectors.build()
    for c in cases:
        modes = {
            "empty": [],
            "supplied": [(s, docs[s]) for s in c.supplied],
            "keyword": idx.lexical(c.question),
            "expanded": idx.expand(c.question),
        }
        if vectors:
            dense = vectors.search(c.question, 10)
            modes.update(semantic=dense[:5], hybrid=fuse(modes["expanded"], dense))
        for mode, passages in modes.items():
            answer, trace, status = check(c.question, passages)
            used = {s for step in trace for s in step["sources"]}
            gold = set(c.evidence)
            row = {
                "id": c.uid,
                "question": c.question,
                "mode": mode,
                "category": c.category,
                "expected": c.answer,
                "required": c.evidence,
                "retrieved": [s for s, _ in passages],
                "cited": sorted(used),
                "answer": answer,
                "status": status,
                "supported": answer == c.answer and used == gold,
                "complete": gold <= set(dict(passages)),
            }
            if ordered is not None:
                row["proposal"] = ordered.answer(c.question, [t for _, t in passages])
            rows.append(row)
    idx.close()
    stats = {}
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        stats[mode] = {
            "supported": sum(r["supported"] for r in group),
            "categories": {
                k: sum(r["supported"] for r in group if r["category"] == k)
                for k in ("direct", "multi", "conflict", "missing")
            },
            "complete_of_70": sum(
                r["complete"] for r in group if r["category"] in ("direct", "multi")
            ),
            "wrong_assertions": sum(
                not r["supported"] and r["answer"] != "UNKNOWN" for r in group
            ),
        }
        if ordered is not None:
            stats[mode]["proposal_exact"] = sum(
                r["proposal"] == r["expected"] for r in group
            )
    return {
        "split": split,
        "fingerprint": fingerprint(docs, cases),
        "encoder": vectors.key if vectors else None,
        "stats": stats,
        "rows": rows,
    }


def scenarios():
    """Three sources per task, 10 replacements, 20 other corrections, restart and rollback."""
    counts = Counter()
    trace = []
    with tempfile.TemporaryDirectory() as folder:
        target = str(Path(folder) / "trial.db")
        g = GraphModel(target)
        lib = Library(g, "trial")
        for i in range(30):
            lib.store(f"equipment/{i}", [f"The pump of Engine{i} is Pump{i}."])
            lib.store(f"site/{i}", [f"The site of Pump{i} is Bay{i}."])
            records = [f"The load of Bay{i} is {i + 100}."]
            expected = str(i + 100)
            if i >= 25:
                records.append(f"The load of Bay{i} is {i + 400}.")
                expected = "CONFLICT"
            elif i >= 20:
                records = [f"The color of Bay{i} is Blue."]
                expected = "UNKNOWN"
            lib.store(f"measure/{i}", records)
            question = f"What is the load of the site of the pump of Engine{i}?"

            def checked(value, question=question, i=i):
                r = lib.ask(question)
                used = {e["origin"] for e in r["evidence"] if e["used"]}
                required = {f"equipment/{i}", f"site/{i}"}
                if value != "UNKNOWN":
                    required.add(f"measure/{i}")
                trace.append(
                    {
                        "question": question,
                        "expected": value,
                        "answer": r["answer"],
                        "steps": r["steps"],
                    }
                )
                return (
                    r["answer"] == value and required == used and len(r["steps"]) == 3
                )

            counts["complete_of_30"] += checked(expected)
            if i < 10:
                lib.store(f"measure/{i}", [f"The load of Bay{i} is {i + 800}."])
                counts["revised_of_10"] += checked(str(i + 800))
        for i in range(100):
            lib.store(f"prior/{i}", [f"The label of Unit{i} is Tag{i}."])

        def retained():
            return sum(
                lib.ask(f"What is the label of Unit{i}?")["answer"] == f"Tag{i}"
                for i in range(100)
            )

        counts["before_of_100"] = retained()
        versions = []
        for i in range(20):
            origin = f"edit/{i}"
            old = lib.store(origin, [f"The owner of Depot{i} is Old{i}."])
            versions.append(old["revision"])
            lib.store(origin, [f"The owner of Depot{i} is New{i}."])
        g.db.close()
        g = GraphModel(target)
        lib = Library(g, "trial")
        counts["retained_of_100"] = retained()
        for i, rev in enumerate(versions):
            q = f"What is the owner of Depot{i}?"
            counts["corrected_of_20"] += lib.ask(q)["answer"] == f"New{i}"
            lib.rollback(rev)
            counts["restored_of_20"] += lib.ask(q)["answer"] == f"Old{i}"
        g.db.close()
    return {"counts": dict(counts), "tasks": trace}


def profile(n=100):
    """Fresh, disposable DB. No PyTorch import. Measure SQL, graph and provenance lookup."""
    docs, cases = build("dev")
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "speed.db")
        g = GraphModel(path)
        lib = Library(g, "trial")
        for key, body in docs.items():
            lib.store(key, [body])
        g.db.close()
        start = time.perf_counter()
        g = GraphModel(path)
        lib = Library(g, "trial")
        opened = time.perf_counter()
        rows = []
        for c in cases[:n]:
            t = time.perf_counter()
            r = lib.ask(c.question)
            rows.append(
                {
                    "id": c.uid,
                    "ms": 1000 * (time.perf_counter() - t),
                    "answer": r["answer"],
                    "correct": r["answer"] == c.answer,
                }
            )
        g.db.close()
    latencies = sorted(r["ms"] for r in rows)
    return {
        "reopen_ms": 1000 * (opened - start),
        "first_ms": rows[0]["ms"],
        "p95_ms": latencies[math.ceil(0.95 * len(rows)) - 1],
        "process_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        "correct": sum(r["correct"] for r in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("dev", "final"), default="dev")
    cli.add_argument("--encoder")
    cli.add_argument("--ordered")
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    with open(args.out, "x") as dest:
        if args.profile:
            result = profile()
        else:
            model = None
            if args.ordered:
                from neural.ordered import load

                model = load(args.ordered)
            result = evaluate(args.split, model, args.encoder)
            if model:
                result["ordered_sha256"] = hashlib.sha256(
                    Path(args.ordered).read_bytes()
                ).hexdigest()
            if args.split == "dev":
                trial = scenarios()
                result.update(memory=trial["counts"], tasks=trial["tasks"])
                if model:
                    result["reversal"] = paired_predictions()
        json.dump(result, dest, indent=2)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("rows", "tasks")},
                indent=2,
            )
        )

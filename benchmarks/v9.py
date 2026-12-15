"""Offline transfer and language probes. Labels for query rows never enter fit()."""

import json
from pathlib import Path
from random import Random

from agi_engine import GraphModel
from cognition.analogies import fit, predict, programs
from cognition.nesting import teach
from cognition.research import Library

ROOT = Path(__file__).resolve().parents[1] / "examples"
QUESTIONS = [
    ("Where does the boss of River work?", "Annex"),
    ("Who manages the office of River?", "Luca"),
    ("Who supervises River's office?", "Luca"),
    ("Where is the office of the boss of River based?", "Oslo"),
    ("What is the city of River's boss's office?", "Oslo"),
    ("Where does River’s boss work?", "Annex"),
    ("Where is River's boss's office based?", "Oslo"),
    ("What is the city of the office of River's boss?", "Oslo"),
    ("Who runs River's office?", "Luca"),
    ("Where does River's manager work?", "Annex"),
    ("In which city is the office of the boss of River?", "Oslo"),
    ("Where is the workplace of River's boss based?", "Oslo"),
]


def language():
    g = GraphModel(":memory:")
    try:
        lib = Library(g, "demo")
        lib.ingest(ROOT / "v8/facts.txt")
        lesson = json.loads((ROOT / "v9/nest.json").read_text())
        if teach(lib, lesson)["status"] != "learned":
            raise RuntimeError("lesson failed")
        rows = []
        for q, y in QUESTIONS:
            r = lib.ask(q, nested=True)
            rows.append(
                {
                    "question": q,
                    "expected": y,
                    "answer": r["answer"],
                    "status": r["status"],
                }
            )
        return {
            "correct": sum(r["answer"] == r["expected"] for r in rows),
            "abstained": sum(r["answer"] == "UNKNOWN" for r in rows),
            "total": len(rows),
            "rows": rows,
        }
    finally:
        g.db.close()


def measure(seed=17321, count=100):
    rng = Random(seed)
    scores = {}

    def score(key, y, pred):
        d = scores.setdefault(
            key, {"total": 0, "correct": 0, "wrong": 0, "abstained": 0}
        )
        d["total"] += 1
        d[
            "abstained" if pred == "UNKNOWN" else "correct" if pred == y else "wrong"
        ] += 1

    def sample(table, ids):
        mask = sum(1 << i for i in ids)
        return mask, table & mask

    def table(order, ops):
        bits = [1 << j for j in order]
        out = 0
        for i in range(16):
            v = bool(i & bits[0])
            for op, bit in zip(ops, bits[1:]):
                w = bool(i & bit)
                v = (v and w) if op == 0 else (v or w) if op == 1 else (v != w)
            out |= int(v) << i
        return out

    unique = set()
    for _ in range(count):
        ops = rng.choices(range(3), k=3)
        src = table(rng.sample(range(4), 4), ops)
        unique.add(src)
        tgt = table(rng.sample(range(4), 4), ops)
        x = rng.sample(range(16), 16)
        y = rng.sample(range(16), 16)
        train = sample(src, x[:12])
        local = [t for t, _ in programs(4) if t & train[0] == train[1]]
        for i in x[12:]:
            score("source_unseen", src >> i & 1, predict(local, i))
        for name, t in [
            ("matched", tgt),
            (
                "changed",
                table(range(4), [0, 0, 0] if src.bit_count() != 1 else [1, 1, 1]),
            ),
            ("mismatch", sum((i.bit_count() >= 2) << i for i in range(16))),
        ]:
            shown = sample(t, y[:7])
            transferred = fit(4, train, shown)
            fresh = [k for k, _ in programs(4) if k & shown[0] == shown[1]]
            for i in y[7:]:
                gold = t >> i & 1
                score(name + "_transfer", gold, predict(transferred, i))
                score(name + "_target_only", gold, predict(fresh, i))
                score(name + "_majority", gold, int(shown[1].bit_count() >= 4))
    return {
        "seed": seed,
        "worlds": count,
        "distinct_source_functions": len(unique),
        "scores": scores,
    }


if __name__ == "__main__":
    print(json.dumps({"rules": measure(), "language": language()}, indent=2))

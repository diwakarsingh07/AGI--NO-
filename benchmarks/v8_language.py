"""Small hand-written wording probe. New vocabulary is intentionally present."""

import json
from pathlib import Path

from agi_engine import GraphModel
from cognition.grounded import induce
from cognition.research import Library

QUERIES = [
    ("Please show River's boss.", "Jade"),
    ("Find the office of River.", "Port"),
    ("Please find River's boss's office.", "Annex"),
    ("What is the boss of the office of River?", "Luca"),
    ("Show the city of the office of the boss of River.", "Oslo"),
    ("Find River's boss's office's city.", "Oslo"),
    ("Who supervises River?", "Jade"),
    ("Where does River's boss work?", "Annex"),
    ("Tell me River's office.", "Port"),
    ("Which city is River's boss based in?", "Oslo"),
    ("Please find the office of River's boss.", "Annex"),
    ("Office of the boss of River?", "Annex"),
]


def run():
    graph = GraphModel(":memory:")
    try:
        lib = Library(graph, "language")
        root = Path(__file__).resolve().parents[1] / "examples/v8"
        lib.ingest(root / "facts.txt")
        result = induce(lib, json.loads((root / "lesson.json").read_text()))
        if result["status"] != "learned":
            raise RuntimeError(result)
        before = score(lib, QUERIES)
        extended = induce(
            lib, json.loads((root / "more.json").read_text()), extend=True
        )
        if extended["status"] != "learned":
            raise RuntimeError(extended)
        return {
            "original": before,
            "adapted_same_questions": score(lib, QUERIES),
            "additional": score(
                lib,
                [
                    ("Show me the boss of River.", "Jade"),
                    ("What is the city of the office of River's boss?", "Oslo"),
                    ("Who supervises River's office?", "Luca"),
                    ("Where does the boss of River work?", "Annex"),
                    ("Where is River headquartered?", "Port"),
                    ("Who manages River?", "Jade"),
                ],
            ),
        }
    finally:
        graph.db.close()


def score(lib, questions):
    rows = []
    for q, gold in questions:
        r = lib.ask(q, induced=True)
        rows.append(
            {
                "question": q,
                "expected": gold,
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


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

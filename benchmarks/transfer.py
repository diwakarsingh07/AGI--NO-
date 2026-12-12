"""Report exact-match scores separately for learned and symbolic paths."""
import argparse
import json
from agi_engine import AxiomGraph
from cognition.reasoning import solve


def evaluate(rows, checkpoint=None):
    if checkpoint:
        from neural.trainer import load
        checkpoint = load(checkpoint)
    graph = AxiomGraph(":memory:")
    symbolic = neural = total = 0
    try:
        for row in rows:
            result = solve(graph,row["prompt"],checkpoint)
            total += 1
            symbolic += result["answer"] == row["answer"]
            neural += result.get("proposal","").strip() == row["answer"]
    finally:
        graph.db.close()
    if not total:
        raise ValueError("Empty evaluation set")
    return dict(total=total, symbolic=symbolic, neural=neural if checkpoint else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    with open(args.test) as rows:
        print(evaluate(map(json.loads,rows),args.checkpoint))

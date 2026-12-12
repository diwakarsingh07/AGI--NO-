"""Generate ordering tasks with held-out entities and longer test chains."""
import argparse
import json
import random
from pathlib import Path


def examples(prefix, depth, count):
    rng = random.Random(12+depth)
    for i in range(count):
        nodes = rng.sample(range(1000), depth+1)
        names = [f"{prefix}{n}" for n in nodes]
        edges = list(zip(names, names[1:]))
        rng.shuffle(edges)
        facts = ". ".join(f"{a} before {b}" for a,b in edges)
        a, b = names[0], names[-1]
        if i % 2:
            a,b = b,a
        yield {"prompt": f"{facts}. Is {a} before {b}?", "answer": "NO" if i%2 else "YES"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for split, prefix, depth, size in [("train","A",2,256), ("valid","B",2,32), ("test","C",4,32)]:
        with (args.directory / (split+".jsonl")).open("w") as stream:
            for row in examples(prefix, depth, size):
                print(json.dumps(row), file=stream)

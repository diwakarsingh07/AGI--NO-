"""Build a reproducible, source-separated synthetic QA pilot. No retrieved pages."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from neural.trainer import load


def prompt(question, passages):
    return (
        "Reply with one name, UNKNOWN if missing or CONFLICT if inconsistent.\n"
        + "\n".join(passages)
        + "\nQuestion: "
        + question
        + "\nAnswer:"
    )


def examples(part, fixed_prefix=False):
    rng = random.Random({"train": 7341, "validation": 9649}[part])
    roles = [
        ("author", "studio"),
        ("farmer", "village"),
        ("leader", "team"),
        ("speaker", "venue"),
    ]
    for i in range(100000):
        names = set()
        while len(names) < 6:
            suffix = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=5))
            if fixed_prefix:
                prefix = "T" if part == "train" else "H"
            else:
                # Same random draws, disjoint entities even when the suffix repeats.
                index = int.from_bytes(
                    hashlib.sha256(suffix.encode()).digest()[:4], "big"
                )
                prefix = chr(65 + (index + int(part == "validation")) % 26)
            names.add(prefix + suffix)
        a, b, c, d, e, f = sorted(names)
        a, b, c, d, e, f = rng.sample([a, b, c, d, e, f], 6)
        r, s = roles[i % len(roles)]
        kind = rng.choice(["direct", "multi", "conflict", "missing", "update"])

        def fact(x, k, y):
            return rng.choice([f"The {k} of {x} is {y}.", f"{x} lists {y} as its {k}."])

        docs = [fact(a, s, d), fact(e, r, f)]
        question = f"What is the {r} of {a}?"
        target = b
        if kind == "missing":
            target = "UNKNOWN"
        else:
            docs.append(fact(a, r, b))
        if kind == "multi":
            question = f"What is the {s} of the {r} of {a}?"
            docs.append(fact(b, s, c))
            target = c
        if kind == "conflict":
            docs.append(fact(a, r, c))
            target = "CONFLICT"
        if kind == "update":
            docs.append("Superseded record: " + fact(a, r, c))
        rng.shuffle(docs)
        yield {
            "prompt": prompt(question, docs),
            "answer": target,
            "source": f"synthetic-v7/{part}/{i}",
            "kind": kind,
        }


def build(checkpoint, directory, tokens=1000000, fixed_prefix=False):
    if not 1000 <= tokens <= 10000000:
        raise ValueError("Use 1,000 to 10,000,000 tokens")
    _, tok = load(checkpoint)
    path = Path(directory)
    path.mkdir()
    report = {}
    seen = set()
    for part in ("train", "validation"):
        count = 0
        target = tokens if part == "train" else 0
        dest = path / (part + ".jsonl")
        with dest.open("x") as out:
            for n, item in enumerate(examples(part, fixed_prefix), 1):
                digest = hashlib.sha256(item["prompt"].encode()).hexdigest()
                if digest in seen:
                    raise ValueError("Repeated prompt")
                seen.add(digest)
                count += (
                    2
                    + len(tok.encode(item["prompt"] + "\n"))
                    + len(tok.encode(item["answer"]))
                )
                out.write(json.dumps(item) + "\n")
                if count >= target and n >= 64:
                    break
        report[part] = {
            "records": n,
            "tokens": count,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
    (path / "manifest.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint")
    cli.add_argument("directory")
    cli.add_argument("--tokens", type=int, default=1000000)
    cli.add_argument(
        "--fixed-prefix",
        action="store_true",
        help="reproduce the failed prefix baseline",
    )
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))

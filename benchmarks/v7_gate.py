"""Compare two archived decoder runs, never promoting weights or reading web content."""

import argparse
import json
from collections import Counter
from pathlib import Path


def compare(old, new):
    if (
        old.get("split") != "dev"
        or new.get("split") != "dev"
        or old["dataset_sha256"] != new["dataset_sha256"]
    ):
        raise ValueError("Use matched development runs")

    def extract(d):
        rows = [r for r in d["rows"] if r["mode"] == "supplied"]
        if len(rows) != 100 or len({r["id"] for r in rows}) != 100:
            raise ValueError("Expected 100 distinct supplied contexts")
        return sorted(rows, key=lambda v: v["id"])

    a, b = extract(old), extract(new)
    if any(
        x[key] != y[key]
        for x, y in zip(a, b, strict=True)
        for key in ("question", "id", "expected", "passages", "required")
    ):
        raise ValueError("Inputs differ")

    def score(rows):
        correct = unsupported = 0
        outputs = Counter()
        for r in rows:
            guess = r["neural"].strip().casefold()
            ok = guess == r["expected"].casefold()
            correct += ok
            unsupported += not ok and guess != "unknown"
            outputs[guess] += 1
        return {
            "correct": correct,
            "unsupported": unsupported,
            "frequent": outputs.most_common(3),
        }

    before, after = score(a), score(b)
    return {
        "base": before,
        "candidate": after,
        "eligible_for_review": after["correct"] >= before["correct"] + 5
        and after["unsupported"] <= before["unsupported"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.base.read_text()),
                json.loads(args.candidate.read_text()),
            ),
            indent=2,
        )
    )

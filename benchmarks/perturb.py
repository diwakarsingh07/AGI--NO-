"""Probe sensitivity to missing evidence, irrelevant links and role changes."""

from collections import defaultdict

from cognition.evidence import read
from neural.selector import select


def probes():
    for n in range(30):
        a, b, c, d, e, f = (
            f"{prefix}{n}"
            for prefix in ("Alpha", "Beta", "Cedar", "Dune", "Elm", "Fjord")
        )
        q = f"What is the office of the manager of {a}?"
        primary = f"The manager of {a} is {b}."
        second = f"The office of {b} is {c}."
        rival = f"The artist of {a} is {d}."
        related = f"The office of {d} is {e}."
        unrelated = f"The artist of {b} is {f}."
        yield "removed", q, [primary, unrelated], "UNKNOWN"
        yield "added_branch", q, [primary, rival, related, second], c
        yield (
            "swapped_role",
            q.replace("manager", "artist"),
            [primary, rival, related, second],
            e,
        )
        yield (
            "second_disagrees",
            q,
            [primary, second, f"The office of {b} is {e}."],
            "CONFLICT",
        )


def evaluate(net):
    rows = list(probes())
    guesses = select(net, [(q, docs) for _, q, docs, _ in rows])
    scores = defaultdict(lambda: {"cases": 0, "reader": 0, "selector": 0})
    for (kind, q, docs, expected), guess in zip(rows, guesses, strict=True):
        answer, _ = read(q, list(enumerate(docs)))
        scores[kind]["cases"] += 1
        scores[kind]["reader"] += answer == expected
        scores[kind]["selector"] += guess == expected
    return dict(scores)


if __name__ == "__main__":
    import json

    import torch

    from neural.selector import train

    torch.set_num_threads(1)
    print(
        json.dumps(
            {"simple": evaluate(train(hard=False)), "varied": evaluate(train())},
            indent=2,
        )
    )

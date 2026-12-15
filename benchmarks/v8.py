"""Independent fictional vocabularies, new subjects, paired routes and failure controls."""

import argparse
import json
import random
import string
from collections import Counter
from pathlib import Path

from agi_engine import GraphModel
from cognition.grounded import cues_for, induce, parse, trace
from cognition.research import Library


def trial(seed):
    rng = random.Random(seed)
    flipped = bool(seed % 2)
    used = set()

    def word():
        while True:
            text = "".join(rng.choices(string.ascii_lowercase, k=7))
            if text not in used:
                used.add(text)
                return text

    def entity():
        return word().capitalize()

    symbols = [word() for _ in range(4)]
    hidden = {s: [word() for _ in range(n)] for s, n in zip(symbols, [1, 1, 2, 2])}
    graph = GraphModel(":memory:")
    lib = Library(graph, "v8")
    facts = {}

    def link(node, key, value):
        facts.setdefault((node, key), set()).add(value)

    def branch(root, concepts, mode="complete"):
        roles = [r for s in concepts for r in hidden[s]]
        positions = []
        target = root
        for i, role in enumerate(roles):
            node = target
            link(node, word(), entity())
            if i == len(roles) - 1 and mode == "missing":
                return "UNKNOWN", positions
            old = facts.get((node, role))
            target = next(iter(old)) if old else entity()
            link(node, role, target)
            positions.append((node, role, target))
            if i == len(roles) - 1 and mode == "conflict":
                other = entity()
                link(node, role, other)
                positions.append((node, role, other))
                return "CONFLICT", positions
        return target, positions

    samples = []
    for s in symbols:
        for form in [
            "Find {n}'s {s}.",
            "What is the {s} of {n}?",
            "Show the {s} for {n}.",
        ]:
            anchor = entity()
            samples.append([form.format(n=anchor, s=s), branch(anchor, [s])[0]])
    a, b, c, d = symbols
    combos = []
    checks = []
    for bucket, roles in [(combos, [a, b]), (combos, [b, a]), (checks, [a, c])]:
        for rev in (False, True):
            anchor = entity()
            x, y = roles
            question = (
                f"Find the {y} of the {x} of {anchor}?"
                if rev
                else f"Show {anchor}'s {x}'s {y}."
            )
            if flipped:
                question = (
                    f"Find the {x} of the {y} of {anchor}?"
                    if rev
                    else f"Show {anchor}'s {y}'s {x}."
                )
            bucket.append([question, branch(anchor, roles)[0]])
            branch(anchor, roles[::-1])

    tests = []
    for count in (2, 3, 4):
        for _ in range(3):
            roles = rng.sample(symbols, count)
            if count == 2:
                roles = [c, d]
            root = entity()
            for sequence in (roles, roles[::-1]):
                gold, edges = branch(root, sequence)
                sequence = sequence[::-1] if flipped else sequence
                front = "Find " + root + "'s " + "'s ".join(sequence) + "."
                back = (
                    "Show the "
                    + " of the ".join(reversed(sequence))
                    + " for "
                    + root
                    + "."
                )
                for q, order in [(front, sequence), (back, sequence[::-1])]:
                    tests.append((f"concepts_{count}", q, root, order, gold, edges))
    for mode in ("missing", "conflict"):
        for _ in range(4):
            root = entity()
            seq = rng.sample(symbols, 3)
            gold, edges = branch(root, seq, mode)
            seq = seq[::-1] if flipped else seq
            tests.append(
                (
                    mode,
                    "Find " + root + "'s " + "'s ".join(seq) + ".",
                    root,
                    seq,
                    gold,
                    edges,
                )
            )
    entries = sorted((u, k, v) for (u, k), vs in facts.items() for v in vs)
    rng.shuffle(entries)
    texts = {f"The {k} of {u} is {v}.": (u, k, v) for u, k, v in entries}
    lib.store("shuffled", list(texts))
    try:
        learned = induce(
            lib, {"examples": samples, "combinations": combos, "checks": checks}
        )
        if learned["status"] != "learned":
            raise ValueError(learned)
        # Strong reference: infer a two-entry direction table from the same QA data.
        meanings = learned["meanings"]
        table = {}
        for question, answer in combos:
            subject, pos, tokens = parse(lib, question)
            mentions = cues_for(meanings, pos, tokens)
            key = pos < mentions[0][0]
            forward = mentions[0][1] + mentions[1][1]
            table[key] = trace(lib, subject, forward)[0] == answer
        results = {}
        failures = []
        for name, q, root, order, gold, edges in tests:
            group = results.setdefault(name, Counter())
            group["total"] += 1
            result = lib.ask(q, induced=True)
            cited = {texts[r["text"]] for r in result["evidence"] if r["used"]}
            ok = result["answer"] == gold and cited == set(edges)
            group["supported"] += ok
            if not ok:
                failures.append([q, gold, result["answer"], result["status"]])
            # Ablation knows the correct concept words, but always follows surface order.
            flat = [key for s in order for key in learned["meanings"][s]]
            group["literal_answer"] += trace(lib, root, flat)[0] == gold
            shortcut = order if q.startswith("Find ") else order[::-1]
            shortcut_path = [key for s in shortcut for key in learned["meanings"][s]]
            group["fixed_anchor_answer"] += trace(lib, root, shortcut_path)[0] == gold
            _, pos, tokens = parse(lib, q)
            mentions = cues_for(meanings, pos, tokens)
            ordered = order if table[pos < mentions[0][0]] else order[::-1]
            path = [key for cue in ordered for key in meanings[cue]]
            group["learned_table_answer"] += trace(lib, root, path)[0] == gold
            group["v71_answer"] += lib.ask(q)["answer"] == gold
        unknown = 0
        for _, q, *_ in tests[:10]:
            result = lib.ask(word() + " " + q, induced=True)
            unknown += (
                result["status"] == "unseen_word" and result["answer"] == "UNKNOWN"
            )
        return results, unknown, failures, learned["meanings"] == hidden
    finally:
        graph.db.close()


def run(start=1200, count=10):
    if not 1 <= count <= 100:
        raise ValueError("Use 1..100 trials")
    scores = {}
    unknown = grounded = 0
    failures = []
    for seed in range(start, start + count):
        result, correct, errors, match = trial(seed)
        grounded += match
        unknown += correct
        failures.extend(errors)
        for key, row in result.items():
            scores.setdefault(key, Counter()).update(row)
    return {
        "start": start,
        "worlds": count,
        "exact_lexicons": grounded,
        "scores": scores,
        "unknown_word_abstentions": unknown,
        "unknown_word_cases": 10 * count,
        "error_count": len(failures),
        "first_errors": failures[:5],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--start", type=int, default=1200)
    cli.add_argument("--count", type=int, default=10)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = json.dumps(run(args.start, args.count), indent=2)
    if args.out:
        with args.out.open("x") as f:
            f.write(report + "\n")
    print(report)

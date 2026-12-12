"""Infer a finite predictive representation from labelled reset sequences."""

import json
from dataclasses import asdict, dataclass
from itertools import product


@dataclass
class Machine:
    transitions: list
    labels: list
    probes: list

    def predict(self, sequence):
        state = 0
        for symbol in sequence:
            if symbol not in self.transitions[state]:
                raise ValueError("Unseen input symbol")
            state = self.transitions[state][symbol]
        return {"state": state, "label": self.labels[state]}


def infer(samples):
    """Merge histories with matching future observations, refining on conflicts."""
    alphabet = sorted(set("".join(samples)))
    if not 1 <= len(alphabet) <= 8 or "" not in samples:
        raise ValueError("Include the reset label and one to eight input symbols")
    # Require a complete, bounded prefix table. Never invent missing observations.
    depth = max(map(len, samples))
    if depth > 32 or len(samples) != sum(len(alphabet) ** i for i in range(depth + 1)):
        raise ValueError("Training needs all strings through a common depth up to 32")
    prefixes = sorted(samples, key=lambda s: (len(s), s))
    probes = []
    for length in range(depth):
        probes.extend("".join(chars) for chars in product(alphabet, repeat=length))
        ids = {}
        states = {}
        for prefix in prefixes:
            if len(prefix) + length > depth:
                break
            signature = tuple(samples[prefix + suffix] for suffix in probes)
            states[prefix] = ids.setdefault(signature, len(ids))
        transitions = [{} for _ in ids]
        conflict = False
        for prefix, state in states.items():
            if len(prefix) + length == depth:
                continue
            for symbol in alphabet:
                target = states[prefix + symbol]
                if transitions[state].setdefault(symbol, target) != target:
                    conflict = True
                    break
            if conflict:
                break
        if conflict:
            continue
        if any(len(row) != len(alphabet) for row in transitions):
            break
        machine = Machine(transitions, [signature[0] for signature in ids], probes)
        if all(
            machine.predict(seq)["label"] == label for seq, label in samples.items()
        ):
            return machine
    raise ValueError("Need more observations to identify consistent transitions")


def fit_machine(graph, name, data):
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("source"), str)
        or not data["source"].strip()
    ):
        raise ValueError("Supply a named source")
    train, checks = data.get("train"), data.get("check")
    for split in (train, checks):
        if not isinstance(split, dict) or not 2 <= len(split) <= 8192:
            raise ValueError("Supply 2..8192 labelled sequences per split")
        if any(
            not isinstance(k, str) or len(k) > 4096 or not isinstance(v, str)
            for k, v in split.items()
        ):
            raise ValueError("Use string labels and sequences up to 4096 characters")
    if train.keys() & checks.keys():
        raise ValueError("Training and check sequences overlap")
    machine = infer(train)
    if any(machine.predict(seq)["label"] != label for seq, label in checks.items()):
        raise ValueError("Sequence check failed")
    record = {
        "source": data["source"],
        "training": len(train),
        "checks": len(checks),
        "machine": asdict(machine),
    }
    with graph.db:
        graph.db.execute("""CREATE TABLE IF NOT EXISTS learned_machine(
                            name TEXT PRIMARY KEY, record TEXT NOT NULL)""")
        graph.db.execute(
            """INSERT INTO learned_machine VALUES(?,?)
            ON CONFLICT(name) DO UPDATE SET record=excluded.record""",
            (name, json.dumps(record)),
        )
    return record


def load_machine(graph, name):
    exists = graph.db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='learned_machine'"
    ).fetchone()
    row = (
        exists
        and graph.db.execute(
            "SELECT record FROM learned_machine WHERE name=?", (name,)
        ).fetchone()
    )
    if not row:
        raise ValueError("Unknown machine")
    return Machine(**json.loads(row[0])["machine"])

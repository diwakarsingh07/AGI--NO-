"""Import measured numeric problems and search prior and newly composed expressions."""

import json
from pathlib import Path

from cognition.numeric import calculate, discover, render, transfer
from learning.local_trials import FIELDS


def parse(data):
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("source"), str)
        or not data["source"].strip()
    ):
        raise ValueError("Supply a nonempty source")
    fields = data.get("fields")
    if (
        not isinstance(fields, list)
        or not 1 <= len(fields) <= 5
        or not all(isinstance(s, str) and s.strip() for s in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("Supply 1..5 distinct field names")
    seen = set()
    for key in ("train", "check"):
        rows = data.get(key)
        if not isinstance(rows, list) or not 4 <= len(rows) <= 256:
            raise ValueError("Provide 4..256 examples in each split")
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError("Rows must be [inputs, measurement]")
            x, y = row
            if (
                not isinstance(x, list)
                or len(x) != len(fields)
                or any(type(v) is not int or abs(v) > 10**12 for v in [*x, y])
            ):
                raise ValueError(
                    "Use bounded integer observations matching the field list"
                )
            if tuple(x) in seen:
                raise ValueError("Overlapping or repeated inputs")
            seen.add(tuple(x))
    return fields


class MeasuredRules:
    def __init__(self, learner):
        self.learner = learner
        self.db = learner.db
        self.db.execute("""CREATE TABLE IF NOT EXISTS measured_rule(
            name TEXT PRIMARY KEY,fields TEXT NOT NULL,tree TEXT NOT NULL,
            source TEXT NOT NULL,origin TEXT,evidence TEXT NOT NULL)""")

    def library(self, run):
        if run is not None:
            for task in FIELDS:
                _, rule, _ = self.learner._read(run, task)
                yield f"run {run} {task}", len(FIELDS[task]), rule
        for name, fields, tree in self.db.execute(
            "SELECT name,fields,tree FROM measured_rule ORDER BY rowid DESC LIMIT 16"
        ):
            yield name, len(json.loads(fields)), json.loads(tree)

    def learn(self, name, data):
        fields = parse(data)
        if not name.strip():
            raise ValueError("Name required")
        run, _ = self.learner.head()
        origin, rule = transfer(self.library(run), data["train"])
        if rule is None:
            rule = discover(data["train"])
        if rule is None or any(calculate(rule, x) != y for x, y in data["check"]):
            raise ValueError("No validated hypothesis. Collect more varied examples.")
        text = render(rule, fields)
        with self.db:
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO measured_rule VALUES(?,?,?,?,?,?)",
                (
                    name,
                    json.dumps(fields),
                    json.dumps(rule),
                    data["source"],
                    origin,
                    json.dumps(data),
                ),
            ).rowcount
            if not inserted:
                raise ValueError("Choose a fresh name to preserve the previous law")
            event = self.learner.graph._append(
                name,
                text,
                source=data["source"],
                kind="numeric discovery",
                context=json.dumps(fields),
                verified=True,
            )
        self.learner.graph.working.append(event)
        return {
            "name": name,
            "formula": text,
            "reused_from": origin,
            "checks": len(data["check"]),
        }

    def predict(self, name, values):
        row = self.db.execute(
            "SELECT fields,tree,source FROM measured_rule WHERE name=?", (name,)
        ).fetchone()
        if not row:
            raise ValueError("Unknown measured rule")
        fields, tree, source = row
        fields = json.loads(fields)
        if len(values) != len(fields) or any(
            type(v) is not int or abs(v) > 10**12 for v in values
        ):
            raise ValueError(f"Expected bounded integers for {fields}")
        return {
            "prediction": calculate(json.loads(tree), values),
            "source": source,
            "inputs": dict(zip(fields, values)),
        }


def load_data(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf8"))
    except OSError as error:
        raise ValueError(str(error)) from error

"""Induce a numeric operation and its input paths from source-linked examples."""

import itertools
import json
import operator
import re
from fractions import Fraction

from cognition.evidence import NAME, WORD
from cognition.paths import follow

OPS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "min": min,
    "max": max,
}
NUMBER = r"-?\d{1,32}(?:\.\d{1,16}|/\d{1,32})?"


def number(value):
    if not re.fullmatch(NUMBER, str(value)):
        raise ValueError("Use a bounded integer, decimal or fraction")
    try:
        return Fraction(str(value))
    except ZeroDivisionError as e:
        raise ValueError("Invalid denominator") from e


def paths(db, scope, root):
    """Enumerate unambiguous numeric paths up to depth three, with a hard work limit."""
    found = {}
    queue = [(root, (), {root})]
    remaining = 512
    while queue:
        current, path, visited = queue.pop()
        children = {}
        for role, value in db.execute(
            """SELECT DISTINCT role,value FROM research_fact
            WHERE scope=? AND subject=? ORDER BY role,value LIMIT 513""",
            (scope, current),
        ):
            remaining -= 1
            if remaining < 0:
                raise ValueError("Path search exceeded 512 facts")
            children.setdefault(role, []).append(value)
        for role, values in children.items():
            if len(values) != 1:
                continue
            value = values[0]
            branch = path + (role,)
            if re.fullmatch(NUMBER, value):
                found[branch] = number(value)
            elif len(branch) < 3 and value not in visited:
                queue.append((value, branch, visited | {value}))
    if len(found) > 32:
        raise ValueError("Limit the lesson to 32 numeric paths per example")
    return found


def evaluate(rule, values):
    op, a, b = rule
    try:
        return OPS[op](values[tuple(a)], values[tuple(b)])
    except (KeyError, ZeroDivisionError):
        return None


def description(rule):
    op, a, b = rule
    return {"operation": op, "left": ".".join(a), "right": ".".join(b)}


def distinguish(first, second):
    # A synthetic assignment that can separate two surviving hypotheses.
    keys = sorted(set(first[1:] + second[1:]))
    for trial in itertools.permutations([2, 3, 5, 11], len(keys)):
        vals = dict(zip(keys, map(Fraction, trial)))
        answers = [evaluate(r, vals) for r in (first, second)]
        if answers[0] != answers[1]:
            return {
                "hypothetical_inputs": {".".join(k): str(v) for k, v in vals.items()},
                "possible_answers": list(map(str, answers)),
            }
    return None


class Rules:
    def __init__(self, library):
        self.db = library.db
        self.scope = library.scope
        self.db.execute("""CREATE TABLE IF NOT EXISTS research_rule(
            scope TEXT,name TEXT,rule TEXT,lesson TEXT,PRIMARY KEY(scope,name))""")

    def teach(self, lesson):
        if not isinstance(lesson, dict):
            raise ValueError("Expected a lesson object")
        name = lesson.get("name")
        examples = lesson.get("examples")
        checks = lesson.get("checks")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z_]{0,47}", name)
            or not isinstance(examples, dict)
            or not 2 <= len(examples) <= 32
            or not isinstance(checks, dict)
            or not 1 <= len(checks) <= 32
            or set(examples) & set(checks)
        ):
            raise ValueError(
                "Use a lowercase rule name, 2..32 examples and 1..32 independent checks"
            )
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            operations = tuple(OPS)
            parent = lesson.get("reuse")
            if parent is not None:
                if not isinstance(parent, str) or parent == name:
                    raise ValueError("Reuse requires a different existing rule")
                row = self.db.execute(
                    "SELECT rule,lesson FROM research_rule WHERE scope=? AND name=?",
                    (self.scope, parent),
                ).fetchone()
                if not row:
                    raise ValueError("Unknown source rule")
                prior, old = map(json.loads, row)
                for root, label in (old["examples"] | old["checks"]).items():
                    if evaluate(prior, paths(self.db, self.scope, root)) != number(
                        label
                    ):
                        return {"status": "stale_lesson", "subject": root}
                # Copy only the operator. Infer both paths anew on target observations.
                operations = (prior[0],)
            observations = {}
            for root, label in (examples | checks).items():
                if not isinstance(root, str) or not re.fullmatch(NAME, root):
                    raise ValueError("Invalid example subject")
                observations[root] = (paths(self.db, self.scope, root), number(label))
            shared = sorted(
                set.intersection(*(set(observations[r][0]) for r in examples))
            )
            fits = []
            for op in operations:
                for a, b in itertools.permutations(shared, 2):
                    if op not in ("subtract", "divide") and a > b:
                        continue
                    rule = (op, a, b)
                    if all(
                        evaluate(rule, observations[r][0]) == observations[r][1]
                        for r in examples
                    ):
                        fits.append(rule)
            if not fits:
                return {"status": "no_fit"}
            if len(fits) > 1:
                return {
                    "status": "ambiguous",
                    "count": len(fits),
                    "alternatives": [description(r) for r in fits[:2]],
                    "probe": distinguish(*fits[:2]),
                }
            rule = fits[0]
            if any(
                evaluate(rule, observations[r][0]) != observations[r][1] for r in checks
            ):
                return {"status": "failed_check"}
            self.db.execute(
                "INSERT OR REPLACE INTO research_rule VALUES(?,?,?,?)",
                (self.scope, name, json.dumps(rule), json.dumps(lesson)),
            )
            return {"status": "learned", "name": name, **description(rule)}

    def apply(self, name, subject, aliases=None):
        """Aliases explicitly substitute field names in the new domain only."""
        aliases = {} if aliases is None else aliases
        if not isinstance(aliases, dict) or not re.fullmatch(NAME, subject):
            raise ValueError("Expected an entity and a field mapping")
        with self.db:
            self.db.execute("BEGIN")
            row = self.db.execute(
                "SELECT rule,lesson FROM research_rule WHERE scope=? AND name=?",
                (self.scope, name),
            ).fetchone()
            if row is None:
                raise ValueError("Unknown rule in this scope")
            rule, lesson = map(json.loads, row)
            fields = set(rule[1] + rule[2])
            mapped = [aliases.get(r, r) for r in fields]
            if (
                not set(aliases) <= fields
                or any(
                    not isinstance(r, str) or not re.fullmatch(WORD, r) for r in mapped
                )
                or len(set(mapped)) != len(fields)
            ):
                raise ValueError("Map known relation names one-to-one")
            # Do not reuse stale derived results after a correction.
            for root, answer in (lesson["examples"] | lesson["checks"]).items():
                if evaluate(rule, paths(self.db, self.scope, root)) != number(answer):
                    return {
                        "status": "stale_lesson",
                        "answer": "UNKNOWN",
                        "subject": root,
                    }

            def lookup(node, key):
                rows = self.db.execute(
                    """SELECT value,source FROM research_fact
                    WHERE scope=? AND subject=? AND role=? ORDER BY value,source LIMIT 65""",
                    (self.scope, node, key),
                ).fetchall()
                if len(rows) > 64:
                    raise ValueError("Too many supporting facts")
                return rows

            result = {"rule": description(rule), "aliases": aliases, "steps": []}
            numbers = []
            for path in rule[1:]:
                query = subject + "".join("'s " + aliases.get(r, r) for r in path)
                value, steps, status = follow(query, lookup)
                result["steps"].append(steps)
                if status != "complete":
                    return {**result, "answer": value, "status": status}
                if not re.fullmatch(NUMBER, value):
                    return {**result, "answer": "UNKNOWN", "status": "not_numeric"}
                numbers.append(number(value))
            try:
                value = OPS[rule[0]](*numbers)
            except ZeroDivisionError:
                return {**result, "answer": "UNKNOWN", "status": "zero_denominator"}
            return {
                **result,
                "answer": str(value),
                "inputs": list(map(str, numbers)),
                "status": "complete",
            }

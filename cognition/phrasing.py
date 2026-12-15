"""Learn a single-slot question frame from worked subject/answer pairs."""

import json
import re

from cognition.evidence import NAME
from cognition.paths import follow, plan


def normalize(text):
    return " ".join(text.strip().replace("’", "'").split()).rstrip("?.")


def lookup(lib, subject, role):
    rows = lib.db.execute(
        """SELECT value,source FROM research_fact
        WHERE scope=? AND subject=? AND role=? ORDER BY value,source LIMIT 65""",
        (lib.scope, subject, role),
    ).fetchall()
    if len(rows) > 64:
        raise OverflowError
    return rows


def routes(lib, start, answer):
    candidates = set()
    stack = [(start, (), {start})]
    budget = 512
    while stack:
        at, keys, seen = stack.pop()
        rows = lib.db.execute(
            """SELECT role,MIN(value),MAX(value),COUNT(*) FROM research_fact
          WHERE scope=? AND subject=? GROUP BY role LIMIT 513""",
            (lib.scope, at),
        )
        for role, v, last, count in rows:
            budget -= 1
            if budget < 0:
                raise ValueError("Too many branches")
            if v != last or count > 64 or v in seen:
                continue
            path = keys + (role,)
            if v == answer:
                candidates.add(path)
            elif len(path) < 3:
                stack.append((v, path, seen | {v}))
    return candidates


def render(subject, route):
    return subject + "".join("'s " + key for key in route)


def taught(lib, lesson):
    if not isinstance(lesson, dict):
        raise ValueError("Expected a question template with examples and checks")
    pattern = lesson.get("pattern")
    examples = lesson.get("examples")
    checks = lesson.get("checks")
    if (
        not isinstance(pattern, str)
        or not 7 < len(pattern) <= 512
        or pattern.count("{name}") != 1
        or not isinstance(examples, dict)
        or not isinstance(checks, dict)
        or not 2 <= len(examples) <= 32
        or not 1 <= len(checks) <= 32
        or examples.keys() & checks.keys()
    ):
        raise ValueError(
            "Use one {name} slot, 2..32 examples and 1..32 distinct checks"
        )
    pattern = normalize(pattern)
    if plan(pattern.replace("{name}", "SampleNode")):
        raise ValueError("Cannot override a built-in question")
    for root, label in (examples | checks).items():
        if (
            not isinstance(root, str)
            or not re.fullmatch(NAME, root)
            or not isinstance(label, str)
        ):
            raise ValueError("Use named subjects with string answers")
    with lib.db:
        lib.db.execute("BEGIN IMMEDIATE")
        possible = set.intersection(*(routes(lib, s, t) for s, t in examples.items()))
        if len(possible) != 1:
            return {
                "status": "ambiguous" if possible else "no_fit",
                "count": len(possible),
            }
        path = possible.pop()
        if any(path not in routes(lib, s, t) for s, t in checks.items()):
            return {"status": "failed_check"}
        lib.db.execute(
            "INSERT OR REPLACE INTO research_phrase VALUES(?,?,?,?)",
            (lib.scope, pattern, json.dumps(path), json.dumps(examples | checks)),
        )
    return {"status": "learned", "path": path}


def resolve(lib, question, budget):
    def get(s, k):
        return lookup(lib, s, k)

    if plan(question):
        return follow(question, get, budget)
    matches = []
    text = normalize(question)
    for pattern, route, labels in lib.db.execute(
        "SELECT pattern,route,labels FROM research_phrase WHERE scope=?", (lib.scope,)
    ):
        left, right = pattern.split("{name}")
        hit = re.fullmatch(re.escape(left) + f"({NAME})" + re.escape(right), text)
        if hit:
            matches.append((hit[1], json.loads(route), json.loads(labels)))
    if not matches:
        return "UNKNOWN", [], "unsupported_question"
    if len(matches) > 1:
        return "UNKNOWN", [], "ambiguous_question"
    root, path, labels = matches[0]
    for anchor, value in labels.items():
        answer, _, status = follow(render(anchor, path), get)
        if status != "complete" or answer != value:
            return "UNKNOWN", [], "stale_lesson"
    return follow(render(root, path), get, budget)

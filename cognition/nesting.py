"""Learn unary expressions from QA fragments. Recursively parse the entire input."""

import json
import re
from collections import defaultdict
from functools import lru_cache

from cognition.grounded import parse, trace
from cognition.phrasing import routes


def split(lib, q):
    info = parse(lib, q)
    if not info:
        return None
    name = info[0]
    text = q.strip().replace("’", "'").rstrip("?.")
    if re.search(r"[^\w\s']|'(?!s\b)", text):
        return None
    tokens = re.findall(r"'s|\w+", text)
    if tokens.count(name) != 1:
        return None
    i = tokens.index(name)
    tokens = [t.casefold() for t in tokens]
    if q.strip().endswith("?"):
        tokens = ["<question>", *tokens, "</question>"]
        i += 1
    return name, tuple(tokens[:i]), tuple(tokens[i + 1 :])


def learn(lib, examples):
    if not isinstance(examples, list) or not 2 <= len(examples) <= 128:
        raise ValueError("Supply 2..128 examples")
    groups = defaultdict(dict)
    for pair in examples:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(x, str) for x in pair)
        ):
            raise ValueError("Expected text pairs")
        q, y = pair
        parts = split(lib, q)
        if not parts or not any(parts[1:]):
            raise ValueError("Expected one named subject and surrounding words")
        name, left, right = parts
        group = groups[left, right]
        if name in group:
            raise ValueError("Use distinct subjects per expression")
        group[name] = routes(lib, name, y)
    grammar = {}
    for key, records in groups.items():
        options = set.intersection(*records.values())
        if len(records) < 2 or len(options) != 1:
            raise ValueError("Underdetermined or inconsistent expression")
        grammar[key] = options.pop()
    return grammar


def solve(lib, grammar, q, budget):
    parts = split(lib, q)
    if not parts:
        return "UNKNOWN", [], "need_one_subject"
    name, left, right = parts

    @lru_cache(None)
    def paths(i, j):
        if i == len(left) and j == 0:
            return {()}
        found = set()
        for (pre, post), steps in grammar.items():
            a, b = i + len(pre), j - len(post)
            if a <= len(left) and b >= 0 and left[i:a] == pre and right[b:j] == post:
                for inner in paths(a, b):
                    found.add(inner + steps)
                    if len(found) > 1:
                        return found
        return found

    candidates = paths(0, len(right))
    if len(candidates) != 1:
        return "UNKNOWN", [], "ambiguous_parse" if candidates else "unknown_expression"
    return trace(lib, name, candidates.pop(), budget)


def teach(lib, data):
    if not isinstance(data, dict):
        raise ValueError("Expected lesson")  # noqa: TRY004 - CLI validation
    with lib.db:
        lib.db.execute("BEGIN IMMEDIATE")
        grammar = learn(lib, data.get("examples"))
        seen = {split(lib, q)[0] for q, _ in data["examples"]}
        checks = data.get("checks")
        if not isinstance(checks, list) or not 1 <= len(checks) <= 64:
            raise ValueError("Supply fresh checks")
        for item in checks:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("Expected check pair")
            q, y = item
            parts = split(lib, q)
            if not parts or parts[0] in seen:
                raise ValueError("Use fresh check subjects")
            answer, _, status = solve(lib, grammar, q, 6)
            if status != "complete" or answer != y:
                return {"status": "failed_check"}
        lib.db.execute(
            "CREATE TABLE IF NOT EXISTS v9(scope TEXT PRIMARY KEY,lesson TEXT)"
        )
        lib.db.execute(
            "INSERT OR REPLACE INTO v9 VALUES(?,?)",
            (
                lib.scope,
                json.dumps(
                    {
                        "examples": data["examples"],
                        "checks": checks,
                        "paths": list(grammar.values()),
                    }
                ),
            ),
        )
    return {"status": "learned", "expressions": len(grammar)}


def infer(lib, q, budget):
    if not lib.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v9'"
    ).fetchone():
        return "UNKNOWN", [], "untrained"
    row = lib.db.execute("SELECT lesson FROM v9 WHERE scope=?", (lib.scope,)).fetchone()
    if not row:
        return "UNKNOWN", [], "untrained"
    data = json.loads(row[0])
    try:
        grammar = learn(lib, data["examples"])
        if [list(path) for path in grammar.values()] != data["paths"]:
            raise ValueError("Graph changed")
        for check, y in data["checks"]:
            answer, _, status = solve(lib, grammar, check, 6)
            if status != "complete" or answer != y:
                raise ValueError
    except ValueError:
        return "UNKNOWN", [], "stale_lesson"
    return solve(lib, grammar, q, budget)

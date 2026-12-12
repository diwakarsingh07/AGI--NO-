"""Scoped evidence, active comparison and independent ordering checks."""

import json
import re
from itertools import combinations, pairwise

from cognition.reasoning import chain, order


def parse_question(text):
    match = re.fullmatch(
        r"(?:is|does) (\w+) (?:come |happen )?(before|after|smaller than|larger than) (\w+)\??",
        " ".join(text.split()),
        re.IGNORECASE,
    )
    if not match:
        raise ValueError("Ask 'Is X before Y?' or 'Is X smaller than Y?'")
    a, relation, b = match.groups()
    relation = relation.lower()
    if relation in ("after", "larger than"):
        a, b = b, a
    return ("size" if "than" in relation else "order"), (a, b)


def gap(edges, query, skipped=()):
    """Find a missing comparison connecting two already supported partial paths."""
    nodes = sorted(set(query).union(*edges))
    options = []
    for left, right in combinations(nodes, 2):
        if (left, right) in skipped or {left, right} == set(query):
            continue
        if chain(edges, left, right) or chain(edges, right, left):
            continue
        for start, end in (query, query[::-1]):
            for x, y in ((left, right), (right, left)):
                prefix = chain(edges, start, x)
                suffix = chain(edges, y, end)
                if prefix and suffix:
                    options.append((-(len(prefix) + len(suffix)), left, right))
    if options:
        _, left, right = min(options)
        return left, right
    return None


def answer_text(kind, query, verdict, path, missing):
    a, b = query
    relation = "smaller than" if kind == "size" else "before"
    if verdict == "CONTRADICTION":
        return "These observations form a cycle. Recheck the conflicting comparisons."
    if verdict == "UNKNOWN":
        if missing:
            return (
                f"I need another comparison. Is {missing[0]} {relation} {missing[1]}?"
            )
        return f"I have insufficient evidence to order {a} and {b}."
    if a == b:
        return f"No. An item cannot be {relation} itself."
    prefix = "Yes" if verdict == "YES" else "No"
    return (
        f"{prefix}. {path[0]} is {relation} {path[-1]}. Evidence: "
        + f" {relation} ".join(path)
        + "."
    )


class Investigator:
    def __init__(self, graph):
        self.graph = graph
        self.db = graph.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS inquiry_miss(
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, facts TEXT NOT NULL,
                question TEXT NOT NULL, verdict TEXT NOT NULL,
                UNIQUE(scope,facts,question,verdict));
            CREATE TABLE IF NOT EXISTS comparison(
                scope TEXT,kind TEXT,lo TEXT,hi TEXT,
                src TEXT NOT NULL,dst TEXT NOT NULL,source TEXT NOT NULL,
                PRIMARY KEY(scope,kind,lo,hi)) WITHOUT ROWID;
        """)

    def _record(self, scope, kind, left, right, source):
        if not all(
            isinstance(n, str) and re.fullmatch(r"\w+", n) for n in (left, right)
        ):
            raise ValueError("Use single identifiers for entities")
        if (
            left == right
            or not scope.strip()
            or not source.strip()
            or kind not in ("size", "order")
        ):
            raise ValueError(
                "Expected distinct entities, a scope, valid relation and source"
            )
        key = (scope, kind, *sorted((left, right)))
        old = self.db.execute(
            "SELECT src,dst FROM comparison WHERE scope=? AND kind=? AND lo=? AND hi=?",
            key,
        ).fetchone()
        if old == (left, right):
            return "unchanged"
        self.db.execute(
            "INSERT OR REPLACE INTO comparison VALUES(?,?,?,?,?,?,?)",
            (*key, left, right, source),
        )
        status = "revised" if old else "learned"
        self.graph._append(
            scope,
            f"{left} < {right}",
            context=kind,
            source=source,
            expected=f"{old[0]} < {old[1]}" if old else None,
            verified=False,
            kind="comparison",
            reason=status,
        )
        return status

    def teach(self, scope, kind, pairs, source):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            changes = [self._record(scope, kind, a, b, source) for a, b in pairs]
            self._facts(scope, kind)
        return changes

    def _facts(self, scope, kind):
        rows = self.db.execute(
            """SELECT src,dst,source FROM comparison WHERE scope=? AND kind=?
                              ORDER BY lo,hi LIMIT 129""",
            (scope, kind),
        ).fetchall()
        if len(rows) > 128 or len({name for a, b, _ in rows for name in (a, b)}) > 62:
            raise ValueError(
                "Use at most 62 stored entities and 128 comparisons per scope"
            )
        return {(a, b): source for a, b, source in rows}

    def measure(self, scope, folder, left, right):
        observation = file_probe(folder)(left, right)
        if observation:
            return self.teach(scope, "size", [observation[:2]], observation[2])
        # An equal reading invalidates either direction of an old strict comparison.
        with self.db:
            self.db.execute(
                "DELETE FROM comparison WHERE scope=? AND kind='size' AND lo=? AND hi=?",
                (scope, *sorted((left, right))),
            )
            self.graph._append(
                scope,
                f"{left} = {right}",
                context="size",
                source="stat",
                kind="comparison",
                reason="tie",
            )
        return ["tie"]

    def investigate(self, scope, question, model=None, probe=None, budget=0):
        if not scope.strip() or not 0 <= budget <= 16:
            raise ValueError("Use a named scope and a comparison budget of 0..16")
        kind, query = parse_question(question)
        experiments = []
        skipped = set()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            while True:
                facts = self._facts(scope, kind)
                edges = list(facts)
                self.graph.focus(
                    question, edges, ["strict order", "use observed comparisons"]
                )
                hypothesis = None
                if model is not None:
                    from neural.relations import propose

                    hypothesis = propose(model, edges, query)
                verdict, path = order({"facts": edges, "goal": query})
                missing = gap(edges, query, skipped) if verdict == "UNKNOWN" else None
                if not missing or probe is None or len(experiments) >= budget:
                    break
                skipped.add(missing)
                observation = probe(*missing)
                if observation is not None:
                    a, b, source = observation
                    if {a, b} != set(missing):
                        raise ValueError("Probe returned unrelated evidence")
                    self._record(scope, kind, a, b, source)
                experiments.append(
                    {"requested": missing, "observed": observation, "prior": hypothesis}
                )
            if (
                hypothesis is not None
                and hypothesis != verdict
                and verdict != "CONTRADICTION"
            ):
                self.db.execute(
                    """INSERT OR IGNORE INTO inquiry_miss(scope,facts,question,verdict)
                    VALUES (?,?,?,?)""",
                    (scope, json.dumps(edges), json.dumps(query), verdict),
                )
            event = self.graph._append(
                question,
                verdict,
                expected=hypothesis,
                context=scope,
                source="graph consistency check",
                kind="investigation",
                reason=" ".join(path),
                verified=True,
            )
        self.graph.working.append(event)
        return {
            "response": answer_text(kind, query, verdict, path, missing),
            "verdict": verdict,
            "neural_proposal": hypothesis,
            "corrected": hypothesis is not None and hypothesis != verdict,
            "experiments": experiments,
            "gap": missing,
            "evidence": [[a, b, facts[a, b]] for a, b in pairwise(path)],
        }


def file_probe(folder):
    """Compare sizes of explicitly named regular files within one experiment folder."""
    from pathlib import Path

    root = Path(folder).resolve(strict=True)

    def compare(a, b):
        if a == b:
            raise ValueError("Choose two different files")
        paths = [root / name for name in (a, b)]
        if any(not re.fullmatch(r"\w+", n) for n in (a, b)):
            raise ValueError("Invalid file name")
        if any(path.is_symlink() or not path.is_file() for path in paths):
            raise ValueError("Only named regular files are supported")
        x, y = [path.stat().st_size for path in paths]
        if x == y:
            return None
        return (a, b, "stat") if x < y else (b, a, "stat")

    return compare

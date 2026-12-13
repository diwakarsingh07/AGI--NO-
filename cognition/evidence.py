"""Local text retrieval and an explicit controlled-English comparison baseline."""

import re
import sqlite3
from collections import defaultdict

NAME = r"[A-Z][a-zA-Z0-9_]+"
WORD = r"[a-z]+"


# Parse one assertion per passage. Unknown syntax is ignored.
def triple(text):
    patterns = [
        (rf"The ({WORD}) of ({NAME}) is ({NAME})\.", (2, 1, 3)),
        (rf"({NAME}) lists ({NAME}) as its ({WORD})\.", (1, 3, 2)),
    ]
    for pattern, positions in patterns:
        match = re.fullmatch(pattern, text)
        if match:
            return tuple(match[i] for i in positions)
    return None


def read(question, passages):
    # No benchmark labels, domain names, ID conventions or global index here.
    facts = defaultdict(list)
    for source, text in passages:
        parsed = triple(text)
        if parsed:
            subject, relation, value = parsed
            facts[subject, relation].append((value, source))
    # Drop an optional type label directly before a named entity.
    question = re.sub(r"\bthe [a-z]+ (?=[A-Z][a-zA-Z0-9_]+[?.]?$)", "", question)
    words = re.findall(r"\w+", question)
    nodes = {s for s, _ in facts if s in words}
    if len(nodes) != 1:
        return "UNKNOWN", []
    current = nodes.pop()
    evidence = []
    for relation in reversed(
        [
            w
            for w in words
            if w.islower()
            and w
            not in {
                "a",
                "the",
                "of",
                "for",
                "is",
                "to",
                "listed",
                "belongs",
                "what",
                "which",
                "name",
            }
        ]
    ):
        entries = facts.get((current, relation), [])
        if not entries:
            return "UNKNOWN", evidence
        evidence.extend(src for _, src in entries)
        values = {v for v, _ in entries}
        if len(values) > 1:
            return "CONFLICT", evidence
        current = values.pop()
    return (current, evidence) if evidence else ("UNKNOWN", [])


class Index:
    def __init__(self, docs=None, *, db=None, scope="benchmark"):
        self.scope = scope
        self.owned = db is None
        self.db = db if db is not None else sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS research_pages USING fts5(scope UNINDEXED,source UNINDEXED,body)"
        )
        if docs:
            self.db.executemany(
                "INSERT INTO research_pages VALUES (?,?,?)",
                ((scope, s, t) for s, t in docs.items()),
            )

    def close(self):
        if self.owned:
            self.db.close()

    def lexical(self, text, k=5):
        tokens = sorted(
            set(re.findall(r"\w+", text.casefold()))
            - {"is", "the", "for", "as", "its", "of", "which", "what", "to"}
        )
        if not tokens:
            return []
        expression = " OR ".join('"' + v + '"' for v in tokens[:64])
        return self.db.execute(
            "SELECT source,body FROM research_pages WHERE research_pages MATCH ? AND scope=? ORDER BY rank,source LIMIT ?",
            (expression, self.scope, k),
        ).fetchall()

    def expand(self, text, k=5):
        initial = self.lexical(text, k)
        seeds = set(re.findall(r"\w+", text))
        primary = [
            item
            for item in initial
            if seeds.intersection(re.findall(NAME, item[1])) - {"The", "For"}
        ]
        links = []
        visited = set()
        for _, body in primary:
            for entity in re.findall(NAME, body):
                if (
                    entity not in seeds
                    and entity not in {"The", "For"}
                    and entity not in visited
                    and len(visited) < 10
                ):
                    visited.add(entity)
                    links.extend(self.lexical(entity + " " + text, k))
        return list(dict.fromkeys(primary + links + initial))[:k]

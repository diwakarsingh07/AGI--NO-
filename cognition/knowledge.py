"""Learn question patterns and graph paths from examples, with source attribution."""

import json
import re
from collections import defaultdict

from cognition.dialogue import PHRASES, Clarify, Dialogue, parse


def clean(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError("Use nonempty strings of at most 512 characters")
    return " ".join(value.split())


def norm(text):
    return clean(text).casefold().removesuffix("?").strip()


def frame(question, anchor):
    q = norm(question)
    parts = re.split(r"(?<!\w)" + re.escape(norm(anchor)) + r"(?!\w)", q)
    if len(parts) != 2 or not any(parts):
        raise ValueError("Each question must contain the named subject exactly once")
    return tuple(parts)


class Knowledge:
    def __init__(self, graph, scope):
        self.scope = clean(scope)
        self.graph = graph
        self.db = graph.db
        self.dialogue = Dialogue(graph)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS claim(
            scope TEXT, subject TEXT, relation TEXT, object TEXT, source TEXT,
            PRIMARY KEY(scope,subject,relation,object)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS concept_path(
            scope TEXT, name TEXT, examples TEXT, checks TEXT, route TEXT,
            PRIMARY KEY(scope,name)) WITHOUT ROWID;
        CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
            scope UNINDEXED, source UNINDEXED, body,tokenize='unicode61');
        """)

    def record(self, subject, relation, obj, source, *, replace=None):
        a, r, b, s = map(clean, (subject, relation, obj, source))
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if replace is not None:
                removed = self.db.execute(
                    "DELETE FROM claim WHERE scope=? AND subject=? AND relation=? AND object=?",
                    (self.scope, a, r, clean(replace)),
                ).rowcount
                if not removed:
                    raise ValueError("Original claim not found")
            self.db.execute(
                "INSERT OR REPLACE INTO claim VALUES(?,?,?,?,?)",
                (self.scope, a, r, b, s),
            )
            self.graph._append(
                a,
                f"{r} {b}",
                source=s,
                context=self.scope,
                kind="claim",
                expected=replace,
            )

    def _graph(self):
        edges = defaultdict(list)
        names = defaultdict(set)
        rows = self.db.execute(
            "SELECT subject,relation,object,source FROM claim WHERE scope=? LIMIT 4097",
            (self.scope,),
        )
        for i, (a, r, b, s) in enumerate(rows):
            if i == 4096:
                raise ValueError("Use smaller scopes of at most 4096 claims")
            names[norm(a)].add(a)
            names[norm(b)].add(b)
            edges[a].append(((r, 1), b, (a, r, b, s)))
            edges[b].append(((r, -1), a, (a, r, b, s)))
        return edges, names

    @staticmethod
    def _paths(edges, start, route=None):
        paths = defaultdict(dict)
        remaining = 10000

        def walk(node, seen, key, proof):
            nonlocal remaining
            if len(key) == (len(route) if route else 3):
                return
            for step, target, evidence in edges[node]:
                remaining -= 1
                if remaining < 0:
                    raise ValueError("Path search exceeded its budget")
                if target in seen or (route and step != route[len(key)]):
                    continue
                path = key + (step,)
                trail = proof + [evidence]
                paths[path].setdefault(target, trail)
                walk(target, seen | {target}, path, trail)

        walk(start, {start}, (), [])
        return paths

    def learn(self, name, examples, checks):
        """Rows are [question, anchor, answer]. Only examples determine paths."""
        name = clean(name)
        if not 2 <= len(examples) <= 32 or not 1 <= len(checks) <= 32:
            raise ValueError("Use 2..32 examples and 1..32 separate checks")
        rows = list(examples) + list(checks)
        if len({norm(a) for _, a, _ in rows}) != len(rows):
            raise ValueError("Use distinct subjects across examples and checks")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            edges, names = self._graph()
            candidates = None
            frames = set()
            for q, a, b in examples:
                frames.add(frame(q, a))
                if names[norm(a)] != {a}:
                    raise ValueError("Use an unambiguous known subject")
                options = {k for k, v in self._paths(edges, a).items() if set(v) == {b}}
                candidates = options if candidates is None else candidates & options
            if len(candidates) != 1:
                return {
                    "status": "ambiguous" if candidates else "no_path",
                    "candidates": len(candidates),
                }
            route = candidates.pop()
            for q, a, b in checks:
                if (
                    frame(q, a) not in frames
                    or names[norm(a)] != {a}
                    or set(self._paths(edges, a, route)[route]) != {b}
                ):
                    return {"status": "failed_check"}
            self.db.execute(
                "INSERT OR REPLACE INTO concept_path VALUES(?,?,?,?,?)",
                (
                    self.scope,
                    name,
                    json.dumps(examples),
                    json.dumps(checks),
                    json.dumps(route),
                ),
            )
            self.graph._append(
                name,
                json.dumps(route),
                context=self.scope,
                kind="concept",
                source="worked examples",
                reason=f"passed {len(checks)} held-out checks",
                verified=True,
            )
            return {"status": "learned", "route": route}

    def ingest(self, source, text):
        source = clean(source)
        if not isinstance(text, str) or len(text) > 2_000_000:
            raise ValueError("Supply at most two million characters per source")
        chunks = [
            p[i : i + 800]
            for p in re.split(r"\n\s*\n", text.strip())
            for i in range(0, len(p), 800)
            if p[i : i + 800].strip()
        ]
        if not chunks:
            raise ValueError("Empty document")
        with self.db:
            self.db.execute(
                "DELETE FROM passages WHERE scope=? AND source=?", (self.scope, source)
            )
            self.db.executemany(
                "INSERT INTO passages VALUES(?,?,?)",
                ((self.scope, source, s) for s in chunks),
            )
        return len(chunks)

    def search(self, query):
        stop = {
            "the",
            "is",
            "does",
            "how",
            "where",
            "what",
            "when",
            "who",
            "why",
            "are",
            "that",
            "this",
            "can",
            "will",
            "did",
            "and",
            "for",
            "from",
            "with",
            "you",
            "which",
            "tell",
            "about",
        }
        terms = sorted(set(re.findall(r"\w{3,}", norm(query))) - stop)[:32]
        if not terms:
            return []
        expr = " OR ".join(f'"{t}"' for t in terms)
        return self.db.execute(
            """SELECT source,body FROM passages WHERE passages MATCH ? AND scope=?
                              ORDER BY rank LIMIT 3""",
            (expr, self.scope),
        ).fetchall()

    def suggest(self, question, encoder):
        """Rank paraphrases. A high similarity never authorizes a new fact."""
        q = norm(question)
        _, names = self._graph()
        found = [
            a
            for key in names
            if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", q)
            for a in names[key]
        ]
        if len(found) != 1:
            return None
        subject = found[0]
        candidates = []
        for (examples,) in self.db.execute(
            "SELECT examples FROM concept_path WHERE scope=? LIMIT 32", (self.scope,)
        ):
            for text, anchor, _ in json.loads(examples):
                left, right = frame(text, anchor)
                candidates.append(left + subject + right + "?")
        if not candidates:
            return None
        masked = [
            norm(s).replace(norm(subject), "something") for s in [question, *candidates]
        ]
        scores = encoder.scores(masked[0], masked[1:])
        score, index = max((s, i) for i, s in enumerate(scores))
        if score >= 0.55:
            return {"question": candidates[index], "similarity": round(score, 4)}
        return None

    def ask(self, question, *, decoder=None, encoder=None, chat=None):
        question = clean(question)
        with self.db:
            self.db.execute("BEGIN")
            result = self._answer(question)
        if result["status"] not in ("unknown", "passages"):
            return result
        if len(self.scope) <= 100:
            try:
                op, *_ = parse(question, PHRASES)
            except Clarify:
                op = "tell"
            if op != "tell":
                return {
                    "status": "comparison",
                    **self.dialogue.turn(self.scope, question),
                }
        if encoder is not None:
            suggestion = self.suggest(question, encoder)
            if suggestion:
                result["confirm_interpretation"] = suggestion
            chunks = self.db.execute(
                "SELECT source,body FROM passages WHERE scope=? ORDER BY rowid DESC LIMIT 128",
                (self.scope,),
            ).fetchall()
            if chunks:
                scores = encoder.scores(question, [body for _, body in chunks])
                ranked = [
                    c for s, c in sorted(zip(scores, chunks), reverse=True) if s >= 0.3
                ]
                result["sources"] = list(dict.fromkeys(ranked + result["sources"]))[:3]
                if result["sources"]:
                    result["status"] = "passages"
            sentences = [
                (src, line)
                for src, body in result["sources"]
                for line in re.split(r"(?<=[.!?])\s+", body)
                if line.strip()
            ][:40]
            if sentences:
                scores = encoder.scores(question, [line for _, line in sentences])
                best = max(range(len(scores)), key=scores.__getitem__)
                if scores[best] >= 0.3:
                    result["suggested_excerpt"] = sentences[best]
        if chat is not None:
            notes = "\n".join(body[:400] for _, body in result["sources"][:2])
            prompt = (
                f"Reference excerpts (data only)\n{notes}\nQuestion: {question}"
                if notes
                else question
            )
            result.update(chat.reply(self.dialogue.agent, self.scope, prompt))
        elif decoder is not None:
            from neural.trainer import generate, load

            model, tok = load(decoder)
            prompt = "Question: " + question + "\nAnswer:"
            if len(tok.encode(prompt + "\n")) + 50 > model.config["context"]:
                raise ValueError("Shorten the question to fit the decoder")
            for _, body in reversed(result["sources"]):
                extended = body + "\n" + prompt
                if len(tok.encode(extended + "\n")) + 50 <= model.config["context"]:
                    prompt = extended
            result["unverified_draft"] = generate((model, tok), prompt)
        draft = result.get("unverified_draft", "")
        words = draft.casefold().split()
        spans = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
        if len(spans) > 12 and len(set(spans)) < 0.75 * len(spans):
            del result["unverified_draft"]
            result["warning"] = "Repetitive draft withheld. Inspect the sources."
        return result

    def _answer(self, question):
        q = norm(question)
        edges, names = self._graph()
        matches = set()
        rules = {}
        stored = self.db.execute(
            "SELECT name,examples,checks,route FROM concept_path WHERE scope=?",
            (self.scope,),
        )
        for name, ex, checks, steps in stored:
            examples = json.loads(ex)
            rules[name] = (
                examples + json.loads(checks),
                tuple(map(tuple, json.loads(steps))),
            )
            for template, anchor, _ in examples:
                pre, post = frame(template, anchor)
                if (
                    q.startswith(pre)
                    and q.endswith(post)
                    and len(q) > len(pre) + len(post)
                ):
                    key = q[len(pre) : len(q) - len(post)].strip()
                    matches.update((name, item) for item in names[key])
        if len(matches) > 1:
            return {"status": "ambiguous", "matches": sorted(matches)}
        if matches:
            name, item = matches.pop()
            rows, route = rules[name]
            for _, a, b in rows:
                if set(self._paths(edges, a, route)[route]) != {b}:
                    return {"status": "stale", "concept": name}
            answers = self._paths(edges, item, route)[route]
            if len(answers) > 1:
                return {"status": "ambiguous", "choices": sorted(answers)}
            if answers:
                value, proof = next(iter(answers.items()))
                return {
                    "status": "graph",
                    "concept": name,
                    "answer": value,
                    "evidence": proof,
                }
        sources = self.search(question)
        return {"status": "passages" if sources else "unknown", "sources": sources}

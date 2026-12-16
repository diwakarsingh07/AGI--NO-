"""One revisioned local workspace. File locking is handled by the CLI."""
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .graph import Graph
from .language import STARTER, Reader, Passages, normalize, read_fact
from .induction import check, learn_all, run


def label(x):
    if not isinstance(x, str) or not x.strip() or len(x) > 100 or not x.isprintable():
        raise ValueError("Invalid label")
    return " ".join(x.split())


def role(x):
    if not isinstance(x, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", x):
        raise ValueError("Use lowercase relation IDs")
    return x


def frame(x):
    if not isinstance(x, str) or x.count("{a}") != 1:
        raise ValueError("A question needs one {a} slot")
    return normalize(x)


def record(row, n):
    if not isinstance(row, list) or len(row) != n:
        raise ValueError(f"Expected a {n}-element list")
    return row


class State:
    def __init__(self, root, events):
        self.events = events
        self.sources = {}
        for e in events:
            if e["record"] is None:
                self.sources.pop(e["source"], None)
            else:
                self.sources[e["source"]] = e["record"]
        facts, notes, questions, lessons, tasks = [], [], [], [], {}
        for r, item in STARTER.items():
            questions.extend((f, (r,)) for f in item["questions"])
        for source, item in self.sources.items():
            allowed = {"facts", "notes", "statements", "questions", "lessons", "tasks", "feedback"}
            if not isinstance(item, dict) or not item or set(item)-allowed:
                raise ValueError("Unsupported source field")
            if any(not isinstance(value, list) for k, value in item.items() if k != "tasks"):
                raise ValueError("Source rows must be lists")
            for row in item.get("facts", []):
                a, r, b = record(row, 3)
                facts.append((label(a), role(r), label(b), source))
            for s in item.get("statements", []):
                triple = read_fact(s, STARTER)
                if not triple:
                    raise ValueError("Unrecognized fact. Use an explicit triple or a verbatim note.")
                a, r, b = triple
                facts.append((label(a), r, label(b), source))
            for note in item.get("notes", []):
                if not isinstance(note, str) or not note.strip():
                    raise ValueError("Expected nonempty notes")
                notes.append((source, note))
            for row in item.get("questions", []):
                q, path = record(row, 2)
                if not isinstance(path, list) or not 1 <= len(path) <= 5:
                    raise ValueError("Supply a route of one to five relations")
                questions.append((frame(q), tuple(map(role, path))))
            lessons.extend(item.get("lessons", []))
            if not isinstance(item.get("tasks", {}), dict):
                raise ValueError("Expected tasks keyed by name")
            for name, rows in item.get("tasks", {}).items():
                if role(name) in tasks:
                    raise ValueError("Task already exists in another source")
                tasks[name] = rows
        if len(tasks) > 24 or len(facts) > 5000:
            raise ValueError("Use smaller local workspaces")
        self.graph = Graph(root/"native", facts)
        self.pending = []
        self.feedback = {}
        for source, item in self.sources.items():
            for row in item.get("feedback", []):
                question, who, answer = record(row, 3)
                key = frame(question)
                self.feedback.setdefault(key, []).append([label(who), label(answer)])
        for q, pairs in self.feedback.items():
            if len(pairs) < 3:
                self.pending.append(dict(frame=q, more_examples=3-len(pairs)))
            else:
                lessons.append([q, pairs])
        for row in lessons:
            q, pairs = record(row, 2)
            if not isinstance(pairs, list) or not 3 <= len(pairs) <= 64:
                raise ValueError("Supply 3..64 worked subject and answer pairs")
            common = None
            seen = set()
            for example in pairs:
                a, b = map(label, record(example, 2))
                if a.casefold() in seen:
                    raise ValueError("Repeated subject")
                seen.add(a.casefold())
                paths = {k for k, p in self.graph.paths(a.casefold()).items()
                         if p[-1][2] == b.casefold()}
                common = paths if common is None else common & paths
            if len(common) == 1:
                questions.append((frame(q), next(iter(common))))
            else:
                self.pending.append(dict(frame=frame(q), alternatives=len(common)))
        self.reader = Reader(questions)
        self.notes = Passages(notes)
        self.tasks, self.macros = learn_all(tasks)

    def ask(self, text):
        text = normalize(text)
        parsed = self.reader.parse(text, self.graph.names)
        if parsed:
            name, route, score = parsed
            result = self.graph.follow(name, route)
            result.update(route=list(route), language_score=score)
            if result["status"] != "unknown":
                return result
        else:
            result = dict(status="unknown", reason="unrecognized question or subject")
        return dict(**result, passages=self.notes.retrieve(text))

    def predict(self, name, values):
        model = self.tasks.get(role(name))
        if not model or not model.get("rule"):
            return dict(status="unknown", reason="no verified sequence rule")
        return dict(status="predicted", answer=run(model["rule"], check(values)), rule=model["rule"])

    def audit(self):
        return dict(revision=len(self.events), sources=list(self.sources),
                    conflicts=self.graph.conflicts, motifs=self.graph.motifs,
                    induced=self.graph.rules, gaps=self.graph.gaps, unresolved_lessons=self.pending,
                    programs=self.tasks, macros=self.macros)


class Agent:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.root/"sources.json"
        self.state = State(self.root, json.loads(self.path.read_text()) if self.path.exists() else [])

    def put(self, source, data):
        source = label(source)
        if data is None and source not in self.state.sources:
            raise ValueError("Unknown source")
        if self.state.sources.get(source) == data:
            return self.state.audit()
        events = self.state.events + [dict(source=source, record=data)]
        raw = json.dumps(events, ensure_ascii=False, allow_nan=False)
        if len(raw.encode()) > 8_000_000:
            raise ValueError("8 MB history limit exceeded")
        new = State(self.root, json.loads(raw))
        with NamedTemporaryFile(mode="w", dir=self.root, delete=False) as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.path)
        before = self.state.graph.rules
        self.state = new
        return dict(**new.audit(), retired=sorted(set(before)-set(new.graph.rules)))

    def feedback(self, source, question, answer):
        """Generalize corrections only when a graph path explains distinct examples."""
        found = self.state.reader.split(question, self.state.graph.names)
        if not found:
            raise ValueError("Supply a single known subject")
        name, q = found
        if not any(p[-1][2] == label(answer).casefold() for p in self.state.graph.paths(name).values()):
            raise ValueError("No supporting path. Correct the underlying facts first.")
        old = self.state.sources.get(source, {})
        if set(old)-{"feedback"}:
            raise ValueError("Use a dedicated feedback source")
        rows = [r for r in old.get("feedback", []) if r[:2] != [q, name]]
        return self.put(source, {"feedback":rows+[[q,name,answer]]})

    def restore(self, source, revision):
        if type(revision) != int or not 0 <= revision <= len(self.state.events):
            raise ValueError("Invalid revision")
        prior = next((e["record"] for e in reversed(self.state.events[:revision])
                      if e["source"] == source), None)
        return self.put(source, prior)

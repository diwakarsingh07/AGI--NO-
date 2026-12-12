"""Versioned, active rule discovery using matched control and intervention trials."""
import json
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache

from cognition.concepts import compose, hypotheses, next_probe


@lru_cache(maxsize=128)
def consistent_rules(width, samples):
    return tuple(rule for rule in hypotheses(width)
                 if all(rule.predict(x) == y for x, y in samples))


class Discovery:
    def __init__(self, graph):
        self.graph = graph
        self.db = graph.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS lab_domain(
                name TEXT PRIMARY KEY, fields TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS lab_trial(
                id INTEGER PRIMARY KEY, domain TEXT REFERENCES lab_domain(name),
                action TEXT NOT NULL, version INTEGER NOT NULL,
                state TEXT NOT NULL, control TEXT NOT NULL, outcome TEXT NOT NULL,
                source TEXT NOT NULL, UNIQUE(domain,action,version,state));
            CREATE INDEX IF NOT EXISTS trial_path ON lab_trial(domain,action,version);
        """)

    @contextmanager
    def snapshot(self, write=False):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield

    def fields(self, domain):
        row = self.db.execute("SELECT fields FROM lab_domain WHERE name=?", (domain,)).fetchone()
        if not row:
            raise ValueError("Unknown domain")
        return json.loads(row[0])

    @staticmethod
    def validate(state, fields):
        if not isinstance(state, str) or len(state) != len(fields) or set(state)-set("01"):
            raise ValueError("Use one binary digit per sensor")

    def _current(self, domain, action, width):
        version = self.db.execute("""
            SELECT max(version) FROM lab_trial WHERE domain=? AND action=?
        """, (domain, action)).fetchone()[0] or 1
        rows = self.db.execute("""
            SELECT state,outcome FROM lab_trial WHERE domain=? AND action=? AND version=?
        """, (domain, action, version))
        data = dict(rows)
        rules = consistent_rules(width, tuple(sorted(data.items())))
        return version, data, rules

    def history(self, domain, action):
        cursor = self.db.execute("""
            SELECT version,state,control,outcome,source FROM lab_trial
            WHERE domain=? AND action=? ORDER BY id
        """, (domain,action))
        keys = [column[0] for column in cursor.description]
        return [dict(zip(keys, row)) for row in cursor]

    def register(self, domain, fields):
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("Provide a domain")
        if (not isinstance(fields, list) or not 1 <= len(fields) <= 6
                or not all(isinstance(f, str) and f.strip() for f in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError("Use 1 to 6 distinct sensor names")
        with self.snapshot(write=True):
            self.db.execute("INSERT OR IGNORE INTO lab_domain VALUES(?,?)",
                            (domain, json.dumps(fields)))
            if self.fields(domain) != fields:
                raise ValueError("Sensor order changed. Use a new domain.")

    def observe(self, domain, action, state, control, outcome, source, *, version=None):
        if not all(isinstance(s, str) and s.strip() for s in (action, source)):
            raise ValueError("Provide action and source")
        fields = self.fields(domain)
        self.validate(state, fields)
        self.validate(outcome, fields)
        if control != state:
            raise ValueError("Unstable control: repeat the matched experiment")
        with self.snapshot(write=True):
            requested = version
            version, data, rules = self._current(domain, action, len(fields))
            if requested is not None and version != requested:
                raise ValueError("Stale trial version")
            if data.get(state) == outcome:
                return {"version": version, "status": "duplicate"}
            if not rules:
                raise ValueError("Unsupported action. Register a new domain for a changed environment.")
            revised = bool(data) and all(r.predict(state) != outcome for r in rules)
            if revised:
                version += 1
            self.db.execute("""
                INSERT INTO lab_trial(domain,action,version,state,control,outcome,source)
                VALUES(?,?,?,?,?,?,?)
            """, (domain,action,version,state,control,outcome,source))
            expected = rules[0].predict(state) if len(rules) == 1 else None
            event = self.graph._append(action, outcome, context=f"{domain} {state}",
                expected=expected, source=source, verified=True, kind="experiment",
                reason="counterexample" if revised else "matched control")
        self.graph.working.append(event)
        status = "revised" if revised else "recorded"
        if sum(x != y for x, y in zip(state, outcome)) > 1:
            status = "unsupported"
        return {"version": version, "status": status}

    def _identified(self, domain, width):
        actions = self.db.execute("SELECT DISTINCT action FROM lab_trial WHERE domain=?", (domain,))
        result = {}
        for action, in actions:
            _, _, candidates = self._current(domain, action, width)
            if len(candidates) == 1:
                result[action] = candidates[0]
        return result

    def _prior(self, domain):
        prior = Counter()
        for name, fields in self.db.execute("SELECT name,fields FROM lab_domain WHERE name<>?", (domain,)):
            for rule in self._identified(name, len(json.loads(fields))).values():
                prior[rule.shape] += 1
        return prior

    def inspect(self, domain, action, transfer=True):
        with self.snapshot():
            fields = self.fields(domain)
            version, data, rules = self._current(domain, action, len(fields))
            result = dict(version=version, trials=len(data), candidates=len(rules))
            if len(rules) == 1:
                return dict(result, status="identified", rule=rules[0].describe(fields))
            if not rules:
                return dict(result, status="unsupported")
            prior = self._prior(domain) if transfer else Counter()
            return dict(result, status="ambiguous", prior_examples=sum(prior.values()),
                        probe=next_probe(rules, len(fields), prior))

    def plan(self, domain, start, goal):
        with self.snapshot():
            fields = self.fields(domain)
            self.validate(start, fields)
            self.validate(goal, fields)
            rules = self._identified(domain, len(fields))
            steps = compose(rules, start, goal)
            return {"status": "found" if steps is not None else "no identified route",
                    "steps": steps}

    def predict(self, domain, action, state):
        with self.snapshot():
            fields = self.fields(domain)
            self.validate(state, fields)
            _, _, rules = self._current(domain, action, len(fields))
            predictions = {rule.predict(state) for rule in rules}
            return predictions.pop() if len(predictions) == 1 else None

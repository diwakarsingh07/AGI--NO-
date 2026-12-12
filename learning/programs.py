"""Induce, validate and retire local transition programs."""

import json
from collections import deque
from hashlib import sha256

from cognition.synthesis import Circuit, diagram, factorize, fragments, synthesize


def validate_window(window, width):
    if not isinstance(window, str) or not window:
        raise ValueError("A history must be a string")
    frames = window.split("/")
    if len(frames) > 4 or any(len(f) != width or set(f) - set("01") for f in frames):
        raise ValueError("Supply 1..4 binary frames matching the sensor order")
    return frames


def validate_dataset(data):
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("source"), str)
        or not data["source"].strip()
    ):
        raise ValueError("Supply the data source")
    fields = data.get("fields")
    if (
        not isinstance(fields, list)
        or not 1 <= len(fields) <= 16
        or not all(isinstance(f, str) and f.strip() for f in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("Supply 1..16 distinct sensor names")
    seen = set()
    lengths = set()
    for split in ("train", "check"):
        rows = data.get(split)
        if not isinstance(rows, list) or not 2 <= len(rows) <= 2048:
            raise ValueError(f"Expected 2..2048 {split} examples")
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 2:
                raise ValueError("Each example is [history, next_state]")
            state, outcome = row
            lengths.add(len(validate_window(state, len(fields))))
            if len(validate_window(outcome, len(fields))) != 1:
                raise ValueError("Outcome needs one frame")
            if state in seen:
                raise ValueError("Duplicate or overlapping histories")
            seen.add(state)
    if len(lengths) != 1:
        raise ValueError("Use the same history length in every row")
    return fields


def circuit_from(text):
    saved = json.loads(text)
    return Circuit(tuple(saved["outputs"]), saved["depth"])


class Programs:
    def __init__(self, graph):
        self.graph = graph
        self.db = graph.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS program(
                id INTEGER PRIMARY KEY AUTOINCREMENT, domain TEXT NOT NULL,
                action TEXT NOT NULL, fields TEXT NOT NULL, source TEXT NOT NULL,
                digest TEXT NOT NULL, circuit TEXT NOT NULL, stats TEXT NOT NULL,
                active INTEGER NOT NULL CHECK(active IN (0,1)),
                created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE UNIQUE INDEX IF NOT EXISTS current_program
                ON program(domain,action) WHERE active=1;
            CREATE TABLE IF NOT EXISTS program_check(
                model INTEGER REFERENCES program(id), state TEXT NOT NULL,
                actual TEXT NOT NULL, source TEXT NOT NULL,
                PRIMARY KEY(model,state,actual)) WITHOUT ROWID;
        """)

    def _templates(self, domain):
        rows = self.db.execute(
            """
            SELECT circuit FROM program WHERE active=1 AND domain<>?
            ORDER BY id DESC LIMIT 32
        """,
            (domain,),
        )
        for (text,) in rows:
            yield from fragments(circuit_from(text).outputs)

    def fit(
        self,
        domain,
        action,
        data,
        *,
        transfer=True,
        max_cost=5,
        budget=120000,
        factor=False,
    ):
        if not domain.strip() or not action.strip():
            raise ValueError("Domain and action required")
        fields = validate_dataset(data)
        digest = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        current = self.db.execute(
            "SELECT max(id) FROM program WHERE domain=?", (domain,)
        ).fetchone()[0]
        if factor:
            model, stats = factorize(data["train"], budget)
        else:
            templates = self._templates(domain) if transfer else ()
            model, stats = synthesize(data["train"], templates, max_cost, budget)
        stats["method"] = "projection" if factor else "composition"
        misses = sum(model.predict(x) != y for x, y in data["check"])
        if misses:
            raise ValueError(f"Rejected candidate: {misses} independent check failures")
        stats.update(training=len(data["train"]), checks=len(data["check"]))
        encoded = json.dumps(vars(model))
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            latest = self.db.execute(
                """
                SELECT id,fields FROM program WHERE domain=? ORDER BY id DESC LIMIT 1
            """,
                (domain,),
            ).fetchone()
            if latest and json.loads(latest[1]) != fields:
                raise ValueError("Sensor schema changed. Use another domain.")
            if (latest and latest[0]) != current:
                raise ValueError("Concurrent update. Retry with the current domain.")
            prior = self.db.execute(
                """
                SELECT id,circuit,active,digest FROM program
                WHERE domain=? AND action=? ORDER BY id DESC LIMIT 1
            """,
                (domain, action),
            ).fetchone()
            if prior and prior[3] == digest and prior[1] == encoded and prior[2]:
                return self.describe(domain, action)
            observations = self.db.execute(
                """
                SELECT c.state,c.actual FROM program_check c JOIN program p ON p.id=c.model
                WHERE p.domain=? AND p.action=?
            """,
                (domain, action),
            )
            for state, actual in observations:
                if (
                    len(state.split("/")) < model.depth
                    or model.predict(state) != actual
                ):
                    raise ValueError(
                        "Conflicts with recorded audit evidence. Use a new domain for drift."
                    )
            self.db.execute(
                "UPDATE program SET active=0 WHERE domain=? AND action=? AND active=1",
                (domain, action),
            )
            model_id = self.db.execute(
                """
                INSERT INTO program(domain,action,fields,source,digest,circuit,stats,active)
                VALUES(?,?,?,?,?,?,?,1)
            """,
                (
                    domain,
                    action,
                    json.dumps(fields),
                    data["source"],
                    digest,
                    encoded,
                    json.dumps(stats),
                ),
            ).lastrowid
            event = self.graph._append(
                action,
                f"accepted model {model_id}",
                context=domain,
                source=data["source"],
                kind="induction",
                verified=True,
            )
            result = self.describe(domain, action)
        self.graph.working.append(event)
        return result

    def _load(self, domain, action):
        row = self.db.execute(
            """
            SELECT id,fields,circuit,source,digest,stats FROM program
            WHERE domain=? AND action=? AND active=1
        """,
            (domain, action),
        ).fetchone()
        if not row:
            raise ValueError("No active program for this domain and action")
        return (
            row[0],
            json.loads(row[1]),
            circuit_from(row[2]),
            row[3],
            row[4],
            json.loads(row[5]),
        )

    def describe(self, domain, action):
        model_id, fields, model, source, digest, stats = self._load(domain, action)
        return dict(
            id=model_id,
            fields=fields,
            source=source,
            dataset_sha256=digest,
            depth=model.depth,
            **stats,
            **diagram(model.outputs, fields),
        )

    def forecast(self, domain, action, state):
        model_id, fields, model, *_ = self._load(domain, action)
        frames = validate_window(state, len(fields))
        if len(frames) < model.depth:
            raise ValueError(f"Need {model.depth} frames to predict")
        return {"id": model_id, "predicted": model.predict(state)}

    def audit(self, domain, action, state, actual, source, version):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            result = self.forecast(domain, action, state)
            if result["id"] != version:
                raise ValueError("Stale model ID")
            prediction = result["predicted"]
            if len(validate_window(actual, len(prediction))) != 1 or not source.strip():
                raise ValueError("Supply one observed state and a source")
            matched = prediction == actual
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO program_check VALUES(?,?,?,?)",
                (version, state, actual, source),
            ).rowcount
            if not matched:
                self.db.execute("UPDATE program SET active=0 WHERE id=?", (version,))
            if inserted:
                event = self.graph._append(
                    action,
                    actual,
                    expected=prediction,
                    context=f"{domain} {state} model {version}",
                    source=source,
                    kind="audit",
                    verified=True,
                )
        if inserted:
            self.graph.working.append(event)
        return dict(result, matched=matched, active=matched)

    def route(self, domain, start, goal, limit=1024):
        rows = self.db.execute(
            """
            SELECT action,fields,circuit,id FROM program
            WHERE domain=? AND active=1 ORDER BY action
        """,
            (domain,),
        ).fetchall()
        if not rows:
            raise ValueError("No active programs")
        width = len(json.loads(rows[0][1]))
        rules = [(name, circuit_from(text), version) for name, _, text, version in rows]
        depth = max(rule.depth for _, rule, _ in rules)
        initial = tuple(validate_window(start, width)[-depth:])
        if len(validate_window(goal, width)) != 1:
            raise ValueError("Goal needs one frame")
        queue = deque([initial])
        parents = {initial: None}
        while queue:
            frames = queue.popleft()
            if frames[-1] == goal:
                steps = []
                while parents[frames] is not None:
                    previous, action, version = parents[frames]
                    steps.append(
                        {"action": action, "id": version, "expected": frames[-1]}
                    )
                    frames = previous
                return {"status": "found", "steps": steps[::-1]}
            for action, rule, version in rules:
                if len(frames) < rule.depth:
                    continue
                outcome = rule.predict("/".join(frames))
                following = (*frames, outcome)[-depth:]
                if following in parents:
                    continue
                if len(parents) >= limit:
                    return {"status": "search limit", "steps": []}
                parents[following] = frames, action, version
                queue.append(following)
        return {"status": "no route with available history", "steps": []}

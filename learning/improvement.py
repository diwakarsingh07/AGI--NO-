"""Bounded observe/train/evaluate cycles with transactional promotion."""

import json
import statistics

from cognition.numeric import calculate, discover, render
from learning.local_trials import FIELDS, in_range, observations, validate


def errors(blob, rows, baseline):
    if blob is None:
        return [abs(y - baseline) for _, y in rows]
    from neural.adaptive import predict

    predictions = predict(blob, [list(x) for x, _ in rows])
    return [abs(y - out) for (_, y), out in zip(rows, predictions, strict=True)]


def score(blob, rows, baseline):
    residuals = errors(blob, rows, baseline)
    return {"mae": statistics.mean(residuals), "worst": max(residuals)}


def passes(previous, candidate):
    return (
        candidate["mae"] < 0.99 * previous["mae"]
        and candidate["worst"] <= previous["worst"]
    )


def choose_rule(previous, rows, gate):
    # An existing law loses authority immediately on any observed counterexample.
    def valid(tree, cases):
        return tree is not None and all(calculate(tree, x) == y for x, y in cases)

    if valid(previous, rows) and valid(previous, gate):
        return previous
    candidate = discover(rows)
    if valid(candidate, gate):
        return candidate
    return None


class Improvement:
    def __init__(self, graph):
        self.graph = graph
        self.db = graph.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS improvement_run(
                id INTEGER PRIMARY KEY AUTOINCREMENT, parent INTEGER REFERENCES improvement_run(id),
                report TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS improvement_model(
                run INTEGER REFERENCES improvement_run(id),task TEXT NOT NULL,
                weights BLOB, rule TEXT NOT NULL, replay TEXT NOT NULL,
                PRIMARY KEY(run,task)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS improvement_head(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                run INTEGER REFERENCES improvement_run(id),revision INTEGER NOT NULL);
            INSERT OR IGNORE INTO improvement_head VALUES(1,NULL,0);
        """)

    def head(self):
        return self.db.execute(
            "SELECT run,revision FROM improvement_head WHERE singleton=1"
        ).fetchone()

    def _read(self, run, task):
        if run is None:
            return None, None, []
        row = self.db.execute(
            "SELECT weights,rule,replay FROM improvement_model WHERE run=? AND task=?",
            (run, task),
        ).fetchone()
        if not row:
            raise ValueError("Missing saved model")
        return (
            row[0],
            json.loads(row[1]),
            [(tuple(x), y) for x, y in json.loads(row[2])],
        )

    def _candidate(self, task, run, cycle, steps):
        from neural.adaptive import fit

        prior, old_rule, replay = self._read(run, task)
        fresh = observations(task, "train", cycle, 96)
        train = list(dict(replay + fresh).items())
        gate = observations(task, "gate", cycle, 64)
        median = statistics.median(y for _, y in train)
        before = score(prior, gate, median)
        proposal = fit(train, prior, steps, cycle)
        after = score(proposal, gate, median)
        accepted = passes(before, after)
        active = proposal if accepted else prior
        residuals = errors(active, train, median)
        hard = sorted(range(len(train)), key=residuals.__getitem__, reverse=True)[:32]
        memory = [train[i] for i in hard]
        rule = choose_rule(old_rule, train, gate)
        report = {
            "reference": "previous" if prior else "training median",
            "before": before,
            "candidate": after,
            "promoted": accepted,
            "training_rows": len(train),
            "formula": render(rule, FIELDS[task]) if rule is not None else None,
        }
        return (active, json.dumps(rule), json.dumps(memory)), report

    def cycle(self, steps=250):
        if not 1 <= steps <= 2000:
            raise ValueError("Choose 1..2000 training steps")
        run, revision = self.head()
        pending = {}
        results = {}
        for task in FIELDS:
            pending[task], results[task] = self._candidate(
                task, run, revision + 1, steps
            )
        report = {"tasks": results, "steps": steps, "seed": revision + 1}
        # Train outside the write transaction. A concurrent winner cannot be overwritten.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.head() != (run, revision):
                raise ValueError("Another run finished first. Retry from the new head.")
            saved = self.db.execute(
                "INSERT INTO improvement_run(parent,report) VALUES(?,?)",
                (run, json.dumps(report, allow_nan=False)),
            ).lastrowid
            self.db.executemany(
                "INSERT INTO improvement_model VALUES(?,?,?,?,?)",
                ((saved, key, *value) for key, value in pending.items()),
            )
            self.db.execute(
                "UPDATE improvement_head SET run=?,revision=revision+1", (saved,)
            )
            event = self.graph._append(
                "local learning",
                f"run {saved}",
                source="measured operations",
                kind="training",
                context=json.dumps([k for k, v in results.items() if v["promoted"]]),
                verified=True,
            )
        self.graph.working.append(event)
        return {"run": saved, **report}

    def rollback(self, expected):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            current, _ = self.head()
            if current != expected:
                raise ValueError("Stale run ID")
            parent = self.db.execute(
                "SELECT parent FROM improvement_run WHERE id=?", (current,)
            ).fetchone()[0]
            if parent is None:
                raise ValueError("No earlier checkpoint")
            self.db.execute(
                "UPDATE improvement_head SET run=?,revision=revision+1", (parent,)
            )
        return {"run": parent}

    def estimate(self, task, values):
        validate(task, values)
        run, _ = self.head()
        if run is None:
            raise ValueError("Run grow first")
        weights, rule, _ = self._read(run, task)
        estimate = None
        supported = in_range(task, values)
        if weights and supported:
            from neural.adaptive import predict

            estimate = predict(weights, [list(values)])[0]
        symbolic = calculate(rule, values) if rule is not None else None
        return {
            "run": run,
            "task": task,
            "inputs": dict(zip(FIELDS[task], values)),
            "outside_trial_range": not supported,
            "neural_estimate": estimate,
            "symbolic_prediction": symbolic,
            "prediction": symbolic if symbolic is not None else estimate,
        }

    def evaluate(self):
        run, _ = self.head()
        if run is None:
            raise ValueError("Run grow first")
        first = self.db.execute(
            """
            WITH RECURSIVE lineage(id,parent) AS (
                SELECT id,parent FROM improvement_run WHERE id=?
                UNION ALL SELECT r.id,r.parent FROM improvement_run r JOIN lineage l ON l.parent=r.id
            ) SELECT id FROM lineage WHERE parent IS NULL
        """,
            (run,),
        ).fetchone()[0]
        report = {}
        for task in FIELDS:
            weights, rule, _ = self._read(run, task)
            rows = observations(task, "test", run, 128)
            large = observations(task, "large", run, 64)
            original, _, _ = self._read(first, task)
            report[task] = {
                "cases": len(rows),
                "large_cases": len(large),
                "large_neural": score(weights, large, 0) if weights else None,
                "large_symbolic_correct": sum(calculate(rule, x) == y for x, y in large)
                if rule is not None
                else None,
                "first_neural": score(original, rows, 0) if original else None,
                "neural": score(weights, rows, 0) if weights else None,
                "symbolic_correct": sum(calculate(rule, x) == y for x, y in rows)
                if rule is not None
                else None,
            }
        return {"run": run, "test": report}

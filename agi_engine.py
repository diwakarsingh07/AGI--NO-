"""Persistent empirical transition model and bounded goal-directed planner."""
import argparse
import json
import math
import re
import sqlite3
from heapq import heappop, heappush
from cognition import lab_cli, inquiry_cli
from episodic import EpisodeMemory
from metacognition import DecisionMonitor




class GraphModel(EpisodeMemory, DecisionMonitor):
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self._init_memory()
        self._init_monitor()
        self.db.executescript("""
            PRAGMA cache_size = -512;
            CREATE TABLE IF NOT EXISTS routine(
                name TEXT PRIMARY KEY, start TEXT NOT NULL, goal TEXT NOT NULL,
                steps TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS symbol (
                id INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edge (
                src INTEGER, action INTEGER, dst INTEGER, count INTEGER NOT NULL,
                PRIMARY KEY(src, action, dst)
            ) WITHOUT ROWID;
        """)

    def observe(self, state, action, outcome, *, expected=None, source='observation'):
        with self.db:
            event = self._record_transition(state, action, outcome, expected, source)
        self.working.append(event)

    def _record_transition(self, state, action, outcome, expected, source):
        ids = []
        for label in (state, action, outcome):
            self.db.execute("INSERT OR IGNORE INTO symbol(label) VALUES (?)", (label,))
            ids.append(self.lookup(label))
        self.db.execute("""
            INSERT INTO edge VALUES (?, ?, ?, 1)
            ON CONFLICT(src, action, dst) DO UPDATE SET count=count+1
        """, ids)

        event = self._append(action, outcome, context=state, source=source,
                             expected=expected, kind="transition", verified=True)
        return event

    def replay_episode(self, event):
        """Compare a past observation with a current plan without adding evidence."""
        row = self.db.execute(
            "SELECT context,actual,expected FROM episode WHERE id=? AND verified=1 AND kind='transition'",
            (event,)).fetchone()
        if row is None:
            raise ValueError("Unknown or unverified episode")
        state, actual, expected = row
        return self.plan(state, actual if expected is None else expected)

    def learn_routine(self, name, start, goal):
        status, steps = self.plan(start, goal)
        if status != "found":
            raise ValueError(status)
        with self.db:
            self.db.execute("""
                INSERT INTO routine VALUES(?,?,?,?)
                ON CONFLICT(name) DO UPDATE SET start=excluded.start,
                goal=excluded.goal,steps=excluded.steps
            """, (name, start, goal, json.dumps(steps)))
        return steps

    def review_routine(self, name):
        row = self.db.execute("SELECT start,goal,steps FROM routine WHERE name=?",
                              (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        start, goal, saved = row
        status, current = self.plan(start, goal)
        original = [tuple(step) for step in json.loads(saved)]
        return {"saved": original, "status": status, "current": current,
                "changed": status != "found" or original != current}

    def lookup(self, label):
        row = self.db.execute("SELECT id FROM symbol WHERE label=?", (label,)).fetchone()
        return row[0] if row else None

    def plan(self, state, goal, budget=1024, *, evidence=None, excluded_first=None):
        """Find a low-cost observed path. Cost = steps + negative log likelihood."""
        start, end = self.lookup(state), self.lookup(goal)
        if start is None or end is None:
            return "unknown state", []
        frontier = [(0.0, start)]
        costs = {start: 0.0}
        parent = {}
        while frontier:
            cost, node = heappop(frontier)
            if cost != costs[node]:
                continue
            if node == end:
                path = []
                while node != start:
                    node, action, outcome = parent[node]
                    path.append((action, outcome))
                return "found", path[::-1]
            if budget <= 0:
                return "search limit", []
            budget -= 1
            rows = self.db.execute("""
                SELECT e.dst, a.label, d.label, e.count,
                       SUM(e.count) OVER(PARTITION BY e.action)
                FROM edge e JOIN symbol a ON a.id=e.action
                JOIN symbol d ON d.id=e.dst WHERE src=?
            """, (node,))
            for target, action, outcome, count, total in rows:
                if node == start and action == excluded_first:
                    continue
                probability = count / total
                if evidence is not None:
                    minimum, threshold = evidence
                    probability = (count + 1) / (total + 2)
                    if total < minimum or probability < threshold:
                        continue
                score = cost + 1 - math.log(probability)
                if score < costs.get(target, math.inf):
                    costs[target] = score
                    parent[target] = (node, action, outcome)
                    heappush(frontier, (score, target))
        return "no known path", []



class AxiomGraph(EpisodeMemory):
    """Ground, forward proof replay over trusted input facts and immutable bridges."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=10)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA cache_size=-512")
        self._init_memory()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS ax_node(
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL
                CHECK(kind IN ('axiom','variable','condition','conclusion')),
                verbatim TEXT NOT NULL, source TEXT NOT NULL,
                UNIQUE(kind,verbatim,source));
            CREATE TABLE IF NOT EXISTS ax_term(
                term TEXT NOT NULL, node INTEGER NOT NULL REFERENCES ax_node,
                weight REAL NOT NULL, PRIMARY KEY(term,node)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS ax_bridge(
                id INTEGER PRIMARY KEY, op TEXT NOT NULL
                CHECK(op IN ('IMPLIES','DERIVES_FROM')),
                output INTEGER NOT NULL REFERENCES ax_node, source TEXT NOT NULL,
                cost REAL NOT NULL CHECK(cost>=0),
                wins INTEGER NOT NULL DEFAULT 0, losses INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS ax_by_output ON ax_bridge(output);
            CREATE TABLE IF NOT EXISTS ax_input(
                bridge INTEGER NOT NULL REFERENCES ax_bridge,
                node INTEGER NOT NULL REFERENCES ax_node, role TEXT NOT NULL
                CHECK(role IN ('premise','REQUIRES_CONDITION')),
                PRIMARY KEY(bridge,node)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS ax_by_input ON ax_input(node,bridge);
            CREATE TABLE IF NOT EXISTS ax_conflict(
                lo INTEGER REFERENCES ax_node, hi INTEGER REFERENCES ax_node,
                CHECK(lo<hi), PRIMARY KEY(lo,hi)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS ax_conflict_hi ON ax_conflict(hi,lo);
            CREATE TABLE IF NOT EXISTS ax_feedback(
                case_id TEXT NOT NULL, bridge INTEGER NOT NULL REFERENCES ax_bridge,
                passed INTEGER NOT NULL CHECK(passed IN (0,1)),
                PRIMARY KEY(case_id,bridge)) WITHOUT ROWID;
        """)

    @staticmethod
    def terms(text):
        # Binary sparse concept vector. Keep the lexicon stable across runs.
        aliases = {"velocity": "speed", "speeds": "speed", "uniform": "constant"}
        return {aliases.get(t, t) for t in re.findall(r"[^\W_]+", text.casefold())}

    def node(self, kind, verbatim, source):
        with self.db:
            key = (kind, verbatim, source)
            self.db.execute("INSERT OR IGNORE INTO ax_node(kind,verbatim,source) VALUES(?,?,?)", key)
            nid, = self.db.execute(
                "SELECT id FROM ax_node WHERE kind=? AND verbatim=? AND source=?", key).fetchone()
            terms = self.terms(verbatim)
            self.db.executemany("INSERT OR IGNORE INTO ax_term VALUES(?,?,?)",
                                ((t, nid, 1/math.sqrt(len(terms))) for t in terms))
            return nid

    def candidates(self, query, limit=8):
        from memory.vector_index import nearest
        return nearest(self.db, self.terms(query), limit)

    def bridge(self, op, premises, conditions, output, source, cost=1.0):
        roles = [(n, "premise") for n in premises]
        if not roles or not math.isfinite(cost) or cost < 0:
            raise ValueError("A bridge needs premises and a finite nonnegative cost")
        roles.extend((n, "REQUIRES_CONDITION") for n in conditions)
        with self.db:
            bid = self.db.execute(
                "INSERT INTO ax_bridge(op,output,source,cost) VALUES(?,?,?,?)",
                (op, output, source, cost)).lastrowid
            self.db.executemany("INSERT INTO ax_input VALUES(?,?,?)",
                                ((bid, n, role) for n, role in roles))
        return bid

    def contradicts(self, a, b):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO ax_conflict VALUES(?,?)", sorted((a, b)))

    def options(self, output):
        """Candidate incoming bridges ordered by cost plus confidence penalty."""
        rows = self.db.execute("SELECT id,cost,wins,losses FROM ax_bridge WHERE output=?", (output,))
        return sorted((cost-math.log((w+1)/(w+l+2)), bid) for bid, cost, w, l in rows)

    def _accept(self, known, node):
        if not self.db.execute("SELECT 1 FROM ax_node WHERE id=?", (node,)).fetchone():
            raise ValueError(f"Unknown fact {node}")
        conflicts = self.db.execute("""
            SELECT hi FROM ax_conflict WHERE lo=? UNION ALL
            SELECT lo FROM ax_conflict WHERE hi=?
        """, (node, node))
        if any(other in known for other, in conflicts):
            raise ValueError(f"Contradictory fact {node}")
        known.add(node)

    def replay(self, facts, path, goal):
        """Return (bridge, output) trace or reject the first invalid step."""
        known = set()
        for fact in facts:
            self._accept(known, fact)
        trace = []
        for bid in path:
            row = self.db.execute("SELECT output FROM ax_bridge WHERE id=?", (bid,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown bridge {bid}")
            for node, role in self.db.execute("SELECT node,role FROM ax_input WHERE bridge=?", (bid,)):
                if node not in known:
                    raise ValueError(f"Bridge {bid} missing {role} {node}")
            self._accept(known, row[0])
            trace.append((bid, row[0]))
        if goal not in known:
            raise ValueError("Goal not established")
        return trace

    def retrieve_path(self, query, facts, trusted_axioms, goal, limit=8, budget=256):
        """Bounded monotone forward search. Replay the returned goal-specific trace."""
        known = set()
        allowed = set(trusted_axioms)
        seeds = set(facts)
        seeds.update(n for n, _, _ in self.candidates(query, limit) if n in allowed)
        for n in sorted(seeds):
            self._accept(known, n)
        frontier = []
        queued = set()
        parent = {}
        order = []

        def enqueue(node):
            rows = self.db.execute("""
                SELECT b.id,b.cost,b.wins,b.losses FROM ax_input i
                JOIN ax_bridge b ON b.id=i.bridge WHERE i.node=?
                AND b.losses=0
            """, (node,))
            for bid, cost, wins, losses in rows:
                if bid not in queued:
                    heappush(frontier, (cost-math.log((wins+1)/(wins+losses+2)), bid))
                    queued.add(bid)

        for node in sorted(seeds):
            enqueue(node)
        while goal not in known and frontier and budget > 0:
            budget -= 1
            _, bid = heappop(frontier)
            queued.remove(bid)
            inputs = [r[0] for r in self.db.execute(
                "SELECT node FROM ax_input WHERE bridge=?", (bid,))]
            if not known.issuperset(inputs):
                continue
            output, = self.db.execute("SELECT output FROM ax_bridge WHERE id=?", (bid,)).fetchone()
            if output in known:
                continue
            self._accept(known, output)
            parent[output] = (bid, inputs)
            order.append(output)
            enqueue(output)
        if goal not in known:
            raise ValueError("Search budget exhausted" if frontier else "No grounded path")
        needed = {goal}
        path = []
        for output in reversed(order):
            if output in needed:
                bid, inputs = parent[output]
                needed.update(inputs)
                path.append(bid)
        return self.replay(seeds, reversed(path), goal)

    def feedback(self, case_id, bridge, passed):
        """Record an independently checked step once per benchmark case/version."""
        if type(passed) is not bool or not case_id:
            raise ValueError("Expected case identifier and Boolean verifier result")
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO ax_feedback VALUES(?,?,?) ON CONFLICT(case_id,bridge) DO NOTHING",
                (case_id, bridge, passed)).rowcount
            if inserted:
                self.db.execute("UPDATE ax_bridge SET wins=wins+?,losses=losses+? WHERE id=?",
                                (int(passed), int(not passed), bridge))
                event = self._append(f"bridge {bridge}", "pass" if passed else "fail",
                                     context=case_id, source="benchmark", kind="proof", expected="pass",
                                     verified=True)
            else:
                old, = self.db.execute("SELECT passed FROM ax_feedback WHERE case_id=? AND bridge=?",
                                       (case_id, bridge)).fetchone()
                if old != passed:
                    raise ValueError("Conflicting verdict for the same benchmark version")


        if inserted:
            self.working.append(event)


def main():
    import sys

    if sys.argv[1:2] == ["v101"]:
        from v101.runtime import main as run_assistant

        return run_assistant(sys.argv[2:])
    if sys.argv[1:2] == ["v100"]:
        from v100.runtime import main as run_experiments

        return run_experiments(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="jarvis.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    observe = commands.add_parser("observe")
    for field in ("state", "action", "outcome"):
        observe.add_argument(field)
    observe.add_argument("--expected")
    observe.add_argument("--source", default="observation")
    recall = commands.add_parser("recall")
    recall.add_argument("query", nargs="?", default="")
    reflect = commands.add_parser("reflect")
    reflect.add_argument("task")
    replay = commands.add_parser("replay")
    replay.add_argument("event", type=int)
    plan = commands.add_parser("plan")
    plan.add_argument("state")
    plan.add_argument("goal")
    decide = commands.add_parser("decide")
    decide.add_argument("state")
    decide.add_argument("goal")
    decide.add_argument("--correct", type=int)
    resolve = commands.add_parser("resolve")
    resolve.add_argument("decision", type=int)
    resolve.add_argument("actual")
    resolve.add_argument("--source", required=True)
    report = commands.add_parser("report")
    report.add_argument("state")
    report.add_argument("goal")
    solve = commands.add_parser("solve")
    solve.add_argument("prompt")
    solve.add_argument("--checkpoint")
    commands.add_parser("acquire").add_argument("file")
    apply = commands.add_parser("apply")
    apply.add_argument("node", type=int)
    apply.add_argument("value")
    simulate = commands.add_parser("simulate")
    simulate.add_argument("state")
    simulate.add_argument("actions", nargs="+")
    commands.add_parser("consolidate")
    grow = commands.add_parser(
        "grow", help="Run local learning cycles on measured data"
    )
    grow.add_argument("--cycles", type=int, default=1)
    grow.add_argument("--steps", type=int, default=250)
    estimate = commands.add_parser("estimate")
    estimate.add_argument("task", choices=("write", "page", "pcm"))
    estimate.add_argument("values", nargs=3, type=int)
    learn_rule = commands.add_parser("learn-rule")
    learn_rule.add_argument("name")
    learn_rule.add_argument("file")
    use_rule = commands.add_parser("use-rule")
    use_rule.add_argument("name")
    use_rule.add_argument("values", nargs="+", type=int)
    commands.add_parser("evaluate-local")
    commands.add_parser("rollback-local").add_argument("run", type=int)
    dynamics = commands.add_parser("dynamics")
    actions = dynamics.add_subparsers(dest="operation", required=True)
    trial = actions.add_parser("demo")
    trial.add_argument("prefix")
    for operation in ("rollout", "plan"):
        parser_step = actions.add_parser(operation)
        parser_step.add_argument("name")
        parser_step.add_argument("state", type=int)
        if operation == "plan":
            parser_step.add_argument("goal", type=int)
            parser_step.add_argument("--horizon", type=int, default=8)
        parser_step.add_argument("controls", type=json.loads, help="JSON list of control pairs")
    from cognition import experiment_lab, knowledge_cli, research

    experiment_lab.configure(commands)

    research.configure(commands)

    knowledge_cli.configure(commands)
    talk = commands.add_parser("talk", help="Scoped order and size dialogue")
    talk.add_argument("scope")
    talk.add_argument("text")
    lab_cli.configure(commands)
    inquiry_cli.configure(commands)
    args = parser.parse_args()
    engine = AxiomGraph if args.command in ("solve", "acquire", "apply") else GraphModel
    model = engine(args.db)
    try:
        if args.command == "world":
            print(json.dumps(experiment_lab.execute(model, args), indent=2))
        elif args.command == "research":
            print(json.dumps(research.execute(model, args), indent=2, ensure_ascii=False))
        elif args.command == "knowledge":
            print(json.dumps(knowledge_cli.execute(model, args), indent=2, ensure_ascii=False))
        elif args.command == "talk":
            from cognition.dialogue import Dialogue

            print(json.dumps(Dialogue(model).turn(args.scope, args.text), indent=2))
        elif args.command == "dynamics":
            from cognition.dynamics import Dynamics

            if args.operation == "demo":
                from benchmarks.dynamics import run

                result = run(model, args.prefix)
            elif args.operation == "plan":
                result = Dynamics(model).plan(
                    args.name, args.state, args.goal, args.controls, args.horizon
                )
            else:
                result = Dynamics(model).rollout(args.name, args.state, args.controls)
            print(json.dumps(result, indent=2))
        elif args.command == "inquiry":
            print(json.dumps(inquiry_cli.execute(model, args), indent=2))
        elif args.command in ("learn-rule", "use-rule"):
            from learning.improvement import Improvement
            from learning.measured_rules import MeasuredRules, load_data

            rules = MeasuredRules(Improvement(model))
            if args.command == "learn-rule":
                print(json.dumps(rules.learn(args.name, load_data(args.file))))
            else:
                print(json.dumps(rules.predict(args.name, args.values)))
        elif args.command in ("grow", "estimate", "evaluate-local", "rollback-local"):
            from learning.improvement import Improvement

            learner = Improvement(model)
            if args.command == "rollback-local":
                print(json.dumps(learner.rollback(args.run)))
                return
            try:
                import torch
            except ImportError as error:
                raise ValueError(
                    "Install PyTorch for the neural learning commands"
                ) from error
            torch.set_num_threads(1)
            if args.command == "grow":
                if not 1 <= args.cycles <= 20:
                    raise ValueError("Choose 1..20 cycles")
                for _ in range(args.cycles):
                    print(json.dumps(learner.cycle(args.steps)), flush=True)
            elif args.command == "estimate":
                print(json.dumps(learner.estimate(args.task, args.values)))
            else:
                print(json.dumps(learner.evaluate(), indent=2))
        elif args.command == "lab":
            print(json.dumps(lab_cli.execute(model, args), indent=2))
        elif args.command == "solve":
            from cognition.reasoning import solve
            print(json.dumps(solve(model, args.prompt, args.checkpoint)))
        elif args.command == "acquire":
            from learning.acquisition import acquire
            print(json.dumps(acquire(model, args.file)))
        elif args.command == "apply":
            from learning.acquisition import apply
            print(apply(model, args.node, args.value))
        elif args.command == "simulate":
            from cognition.world_model import rollout
            print(json.dumps(rollout(model, args.state, args.actions)))
        elif args.command == "consolidate":
            from learning.consolidation import consolidate
            print(json.dumps(consolidate(model)))
        elif args.command == "observe":
            model.observe(args.state, args.action, args.outcome,
                          expected=args.expected, source=args.source)
        elif args.command == "decide":
            print(json.dumps(model.decide(args.state, args.goal, correction_of=args.correct)))
        elif args.command == "resolve":
            print(json.dumps({"matched": model.resolve(args.decision, args.actual, args.source)}))
        elif args.command == "report":
            print(json.dumps(model.report(args.state, args.goal), indent=2))
        elif args.command == "recall":
            print(json.dumps(model.recall(args.query), indent=2))
        elif args.command == "reflect":
            print(json.dumps(model.reflect(args.task), indent=2))
        elif args.command == "replay":
            print(json.dumps(model.replay_episode(args.event)))
        else:
            status, steps = model.plan(args.state, args.goal)
            print(status)
            for action, outcome in steps:
                print(f"{action} -> {outcome}")
    except ValueError as error:
        parser.error(str(error))
    finally:
        model.db.close()


if __name__ == "__main__":
    main()

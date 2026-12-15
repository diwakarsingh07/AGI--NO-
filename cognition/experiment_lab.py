"""Persistent offline experiment sessions. No native actions or external requests."""

import json
import re
from pathlib import Path

from cognition.mechanisms import World, pack, validate


def clause(text, names):
    if (
        not isinstance(text, str)
        or not 1 <= len(text) <= 160
        or not re.fullmatch(r"[\w\s'-]+", text)
    ):
        raise ValueError("Unsupported clause")
    words = text.casefold().split()
    found = [(i, names[x]) for i, x in enumerate(words) if x in names]
    if len(found) != 1:
        raise ValueError("Expected one named variable per clause")
    i, k = found[0]
    words[i] = "*"
    return tuple(words), k


def grammar(world, examples):
    names = {x.casefold(): x for x in world.names}
    if "and" in names or not isinstance(examples, list) or len(examples) > 128:
        raise ValueError("Use up to 128 phrase examples and reserve 'and'")
    patterns = {}
    seen = {}
    for ex in examples:
        if not isinstance(ex, list) or len(ex) != 4:
            raise ValueError("Supply [clause, role, variable, value]")
        text, role, key, value = ex
        frame, k = clause(text, names)
        if (
            k != key
            or role not in ("given", "force", "ask")
            or type(value) != int
            or value not in (0, 1)
            or (role == "given") != (k in world.controls)
        ):
            raise ValueError("Invalid phrase annotation")
        if patterns.setdefault(frame, (role, value)) != (role, value):
            raise ValueError("Conflicting phrase meanings")
        seen.setdefault(frame, set()).add(k)
    if any(len(s) < 2 for s in seen.values()):
        raise ValueError("Demonstrate each construction on two variables")
    return patterns


def ask(world, examples, text):
    if not isinstance(text, str) or not 1 <= len(text) <= 512:
        raise ValueError("Invalid query length")
    names = {x.casefold(): x for x in world.names}
    patterns = grammar(world, examples)
    roles = {"given": {}, "force": {}, "ask": {}}
    try:
        for part in re.split(
            r"\s+and\s+|,\s*", text.strip().removesuffix("?"), flags=re.IGNORECASE
        ):
            phrase, key = clause(part, names)
            if phrase not in patterns:
                return {"status": "unknown_phrase", "clause": part}
            role, value = patterns[phrase]
            if (role == "given") != (key in world.controls) or any(
                key in vals for vals in roles.values()
            ):
                return {"status": "conflicting_roles"}
            roles[role][key] = value
    except ValueError:
        return {"status": "unknown_phrase"}
    if not roles["ask"]:
        return {"status": "missing_question"}
    rows = world.possible(roles["given"], roles["force"])
    outcomes = {
        all((r >> world.names.index(k) & 1) == v for k, v in roles["ask"].items())
        for r in rows
    }
    return {
        "status": "resolved" if len(outcomes) == 1 else "uncertain",
        "answer": ("YES" if True in outcomes else "NO")
        if len(outcomes) == 1
        else "UNKNOWN",
        "interpretation": roles,
    }


def simulator(world, rules):
    """Create an isolated truth-table oracle for synthetic experiments."""
    if not isinstance(rules, dict) or rules.keys() != set(world.nodes):
        raise ValueError("Supply one mechanism per node")
    compiled = []
    for i, k in enumerate(world.nodes):
        spec = rules[k]
        if not isinstance(spec, list) or len(spec) != 2:
            raise ValueError("Expected [parents, binary table]")
        parents, table = spec
        if (
            not isinstance(parents, list)
            or not all(
                isinstance(x, str) and x in world.controls + world.nodes[:i]
                for x in parents
            )
            or len(set(parents)) != len(parents)
            or not isinstance(table, str)
            or len(table) != 1 << len(parents)
            or set(table) - set("01")
        ):
            raise ValueError("Invalid simulator parent order or table")
        compiled.append((k, tuple(parents), table))

    def evaluate(inputs, forced):
        validate(inputs, world.controls, True)
        validate(forced, world.nodes)
        state = dict(inputs)
        for key, parents, table in compiled:
            state[key] = forced.get(key, int(table[pack(state[j] for j in parents)]))
        return {k: state[k] for k in world.nodes}

    return evaluate


class Lab:
    """Append-only snapshots with optimistic revision checks and scoped replay."""

    def __init__(self, db, scope):
        if not isinstance(scope, str) or not scope.isidentifier() or len(scope) > 64:
            raise ValueError("Use a short world identifier")
        self.db = db
        self.scope = scope
        db.execute(
            "CREATE TABLE IF NOT EXISTS world_log(scope TEXT, rev INTEGER, data TEXT NOT NULL, PRIMARY KEY(scope,rev))"
        )

    def load(self, rev=None):
        if rev is not None and (type(rev) != int or rev < 1):
            raise ValueError("Invalid revision")
        row = self.db.execute(
            "SELECT rev,data FROM world_log WHERE scope=? AND (? IS NULL OR rev=?) ORDER BY rev DESC LIMIT 1",
            (self.scope, rev, rev),
        ).fetchone()
        if not row:
            raise ValueError("Unknown world revision")
        return row[0], json.loads(row[1])

    @staticmethod
    def replay(data):
        w = World(
            data["controls"],
            data["nodes"],
            data["degree"],
            data["prior"],
            data["ceiling"],
        )
        for event in data["events"]:
            w.observe(*event)
        return w

    def commit(self, request):
        if not isinstance(request, dict):
            raise ValueError("Supply a JSON object")  # noqa: TRY004 - CLI validation
        valid = {
            "base",
            "restore",
            "controls",
            "nodes",
            "degree",
            "ceiling",
            "imports",
            "events",
            "phrases",
            "simulator",
            "budget",
            "checks",
        }
        if request.keys() - valid:
            raise ValueError("Unexpected experiment key")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rev = self.db.execute(
                "SELECT coalesce(max(rev),0) FROM world_log WHERE scope=?",
                (self.scope,),
            ).fetchone()[0]
            if type(request.get("base")) != int or request["base"] != rev:
                raise ValueError("Stale base revision")
            if rev:
                if request.keys() & {
                    "controls",
                    "nodes",
                    "degree",
                    "ceiling",
                    "imports",
                }:
                    raise ValueError("Use a new scope for schema changes")
                if "restore" in request and request["restore"] is None:
                    raise ValueError("Supply a restore revision")
                _, data = self.load(request.get("restore"))
            else:
                if "restore" in request:
                    raise ValueError("No existing revisions")
                data = {
                    "controls": request.get("controls"),
                    "nodes": request.get("nodes"),
                    "degree": request.get("degree", 2),
                    "ceiling": request.get("ceiling"),
                    "prior": {},
                    "events": [],
                    "phrases": [],
                    "origins": {},
                    "checks": [],
                }
                imports = request.get("imports", {})
                if not isinstance(imports, dict) or len(imports) > 6:
                    raise ValueError("Invalid imports")
                for key, ref in imports.items():
                    if (
                        not isinstance(ref, list)
                        or len(ref) != 3
                        or type(ref[1]) != int
                        or not isinstance(ref[2], str)
                    ):
                        raise ValueError("Pin source, revision and node")
                    _, snapshot = Lab(self.db, ref[0]).load(ref[1])
                    entry = self.replay(snapshot).explain().get(ref[2], {})
                    if "concept" not in entry:
                        raise ValueError("Source mechanism unresolved")
                    data["prior"][key] = entry["concept"]
                    data["origins"][key] = ref
            w = self.replay(data)
            events = request.get("events", [])
            if not isinstance(events, list) or len(events) + len(w.events) > 512:
                raise ValueError("Session limit is 512 observations")
            for event in events:
                if not isinstance(event, list) or len(event) != 3:
                    raise ValueError("Supply [inputs, interventions, outputs]")
                w.observe(*event)
            phrases = request.get("phrases", [])
            if not isinstance(phrases, list):
                raise ValueError("Invalid phrase list")  # noqa: TRY004 - CLI validation
            data["phrases"].extend(phrases)
            grammar(w, data["phrases"])
            budget = request.get("budget", 0)
            if type(budget) != int or not 0 <= budget <= 128:
                raise ValueError("Use 0..128 probes")
            used = 0
            if "simulator" in request:
                used = w.investigate(simulator(w, request["simulator"]), budget)
            elif budget != 0:
                raise ValueError("Autonomous experiments need a local simulator")
            if len(w.events) > 512:
                raise ValueError("Observation limit exceeded")
            checks = request.get("checks", [])
            if not isinstance(checks, list) or len(checks) + len(data["checks"]) > 128:
                raise ValueError("Invalid regression checks")
            data["checks"].extend(checks)
            for check in data["checks"]:
                if not isinstance(check, list) or len(check) != 3:
                    raise ValueError("Invalid regression check")
                x, z, expected = check
                validate(expected, w.nodes)
                if not expected:
                    raise ValueError("Empty regression check")
                result = w.predict(x, z)["local"]
                if any(result[k] != v for k, v in expected.items()):
                    raise ValueError("Regression check failed")
            data["degree"] = w.degree
            data["events"] = w.events
            data["parent"] = request.get("restore", rev)
            self.db.execute(
                "INSERT INTO world_log VALUES(?,?,?)",
                (self.scope, rev + 1, json.dumps(data)),
            )
            return {
                "revision": rev + 1,
                "observations": len(w.events),
                "probes": used,
                "degree": w.degree,
                "mechanisms": w.explain(),
                "next": w.experiment(),
            }

    def query(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected question object")  # noqa: TRY004 - CLI validation
        rev, data = self.load(request.get("revision"))
        w = self.replay(data)
        task = request.get("task", "inspect")
        keys = {
            "predict": {"inputs", "force"},
            "effect": {"inputs", "cause", "outcome"},
            "ask": {"text"},
            "plan": {"start", "goal"},
            "inspect": set(),
            "history": set(),
        }
        if (
            not isinstance(task, str)
            or task not in keys
            or request.keys() - {"task", "revision"} - keys[task]
        ):
            raise ValueError("Unexpected query or argument")
        if task == "predict":
            validate(request.get("force", {}), w.nodes)
            answer = w.predict(request.get("inputs", {}), request.get("force", {}))
        elif task == "effect":
            answer = w.effect(
                request.get("inputs"), request.get("cause"), request.get("outcome")
            )
        elif task == "plan":
            answer = w.plan(request.get("start"), request.get("goal"))
        elif task == "ask":
            answer = ask(w, data["phrases"], request.get("text"))
        elif task == "inspect":
            answer = {
                "degree": w.degree,
                "mechanisms": w.explain(),
                "next": w.experiment(),
                "observations": len(w.events),
                "imports": data["origins"],
                "parent": data["parent"],
            }
        elif task == "history":
            answer = {"events": w.events}
        else:
            raise ValueError("Unknown world query")
        return {"revision": rev, **answer}


def configure(commands):
    p = commands.add_parser("world", help="V30 offline structural learning")
    p.add_argument("scope")
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("learn").add_argument("lesson", type=Path)
    sub.add_parser("query").add_argument(
        "request", type=json.loads, nargs="?", default={}
    )
    sub.add_parser("ask").add_argument("question")


def execute(graph, args):
    lab = Lab(graph.db, args.scope)
    if args.op == "learn":
        try:
            if not args.lesson.is_file() or args.lesson.stat().st_size > 131072:
                raise ValueError("Supply a lesson under 128 KiB")
            return lab.commit(json.loads(args.lesson.read_text(encoding="utf8")))
        except OSError as e:
            raise ValueError(str(e)) from e
    if args.op == "ask":
        return lab.query({"task": "ask", "text": args.question})
    return lab.query(args.request)

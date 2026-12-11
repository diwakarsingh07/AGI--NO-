"""Persistent empirical transition model and bounded goal-directed planner."""
import argparse
import math
import sqlite3
from heapq import heappop, heappush


class GraphModel:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            PRAGMA cache_size = -512;
            CREATE TABLE IF NOT EXISTS symbol (
                id INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edge (
                src INTEGER, action INTEGER, dst INTEGER, count INTEGER NOT NULL,
                PRIMARY KEY(src, action, dst)
            ) WITHOUT ROWID;
        """)

    def observe(self, state, action, outcome):
        with self.db:
            ids = []
            for label in (state, action, outcome):
                self.db.execute("INSERT OR IGNORE INTO symbol(label) VALUES (?)", (label,))
                ids.append(self.lookup(label))
            self.db.execute("""
                INSERT INTO edge VALUES (?, ?, ?, 1)
                ON CONFLICT(src, action, dst) DO UPDATE SET count=count+1
            """, ids)

    def lookup(self, label):
        row = self.db.execute("SELECT id FROM symbol WHERE label=?", (label,)).fetchone()
        return row[0] if row else None

    def plan(self, state, goal, budget=1024):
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
                score = cost + 1 + math.log(total / count)
                if score < costs.get(target, math.inf):
                    costs[target] = score
                    parent[target] = (node, action, outcome)
                    heappush(frontier, (score, target))
        return "no known path", []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="jarvis.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    observe = commands.add_parser("observe")
    for field in ("state", "action", "outcome"):
        observe.add_argument(field)
    plan = commands.add_parser("plan")
    plan.add_argument("state")
    plan.add_argument("goal")
    args = parser.parse_args()
    model = GraphModel(args.db)
    try:
        if args.command == "observe":
            model.observe(args.state, args.action, args.outcome)
        else:
            status, steps = model.plan(args.state, args.goal)
            print(status)
            for action, outcome in steps:
                print(f"{action} -> {outcome}")
    finally:
        model.db.close()


if __name__ == "__main__":
    main()

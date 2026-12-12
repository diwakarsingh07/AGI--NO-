"""Learn source-scoped affine hypotheses from local JSON demonstrations."""
import json
from fractions import Fraction
from pathlib import Path
from cognition.abstraction import affine
from learning.verification import verify_examples


def acquire(graph, path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    name, source = data["name"], data["source"]
    if not name.strip() or not source.strip():
        raise ValueError("Name and source required")

    def points(rows):
        return [(Fraction(str(x)), Fraction(str(y))) for x,y in rows]

    train, checks = points(data["train"]), points(data["check"])
    slope, offset = affine(train)
    if not verify_examples((slope, offset), train, checks):
        raise ValueError("Held-out verification failed")
    text = f"{name} affine hypothesis: y = ({slope})x + ({offset})"
    node = graph.node("axiom", text, source)
    with graph.db:
        graph.db.execute("""
            CREATE TABLE IF NOT EXISTS learned_map(
                node INTEGER PRIMARY KEY REFERENCES ax_node,
                slope TEXT NOT NULL,offset TEXT NOT NULL,evidence TEXT NOT NULL)
        """)
        graph.db.execute("INSERT OR IGNORE INTO learned_map VALUES(?,?,?,?)",
                         (node,str(slope),str(offset),json.dumps(data)))
    return {"node":node, "rule":text, "source":source, "checks":len(checks)}


def apply(graph, node, value):
    exists = graph.db.execute("SELECT 1 FROM sqlite_master WHERE name='learned_map'").fetchone()
    row = exists and graph.db.execute(
        "SELECT slope,offset FROM learned_map WHERE node=?", (node,)).fetchone()
    if not row:
        raise ValueError("Unknown learned map")
    return str(Fraction(row[0])*Fraction(value)+Fraction(row[1]))

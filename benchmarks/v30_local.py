"""Two deliberately matched operations with real, disposable local resources."""

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from cognition.mechanisms import World, records


def insert(x, z):
    assert not z
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE demo(id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        if x["collision"]:
            db.execute("INSERT INTO demo VALUES(1,'seed')")
        sql = (
            "INSERT OR REPLACE INTO demo VALUES(1,?)"
            if x["replace"]
            else "INSERT INTO demo VALUES(1,?)"
        )
        try:
            db.execute(sql, ("ok" if x["valid"] else None,))
        except sqlite3.IntegrityError:
            return {"stored": 0}
        return {"stored": 1}
    finally:
        db.close()


def write(x, z):
    assert not z
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "probe.txt"
        if x["exists"]:
            p.write_text("seed", encoding="ascii")
        try:
            with p.open("w" if x["overwrite"] else "x", encoding="ascii") as f:
                f.write("ok" if x["plain"] else "é")
        except (UnicodeEncodeError, FileExistsError):
            return {"success": 0}
        return {"success": 1}


def run():
    source = World(["collision", "valid", "replace"], ["stored"], 3)
    source.investigate(insert, 8)
    key = source.explain()["stored"]["concept"]
    target = World(["overwrite", "exists", "plain"], ["success"], 3, {"success": key})
    target.investigate(write, 3)
    seen = [x for x, _, _ in target.events]
    held = []
    for i in range(8):
        x = records(target.controls, i)
        if x in seen:
            continue
        p = target.predict(x)
        held.append(
            {
                "inputs": x,
                "local": p["local"]["success"],
                "conditional": p["conditional_on_import"]["success"],
                "actual": write(x, {})["success"],
            }
        )
    return {
        "sqlite_probes": len(source.events),
        "file_probes": len(seen),
        "unseen": held,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))

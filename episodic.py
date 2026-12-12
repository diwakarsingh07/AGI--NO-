"""Local episode journal shared by the planner and proof checker."""
import sqlite3
import re
from collections import deque


class EpisodeMemory:
    def _init_memory(self):
        self.working = deque(maxlen=16)
        self.context = {}
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS episode(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                kind TEXT NOT NULL, task TEXT NOT NULL, context TEXT NOT NULL, source TEXT NOT NULL,
                expected TEXT, actual TEXT NOT NULL, reason TEXT NOT NULL,
                verified INTEGER NOT NULL CHECK(verified IN (0,1)),
                importance INTEGER NOT NULL CHECK(importance BETWEEN 0 AND 10),
                previous INTEGER REFERENCES episode(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS episode_task ON episode(task,id);
            CREATE INDEX IF NOT EXISTS episode_previous ON episode(previous);
            CREATE TABLE IF NOT EXISTS episode_term(
                term TEXT, event INTEGER REFERENCES episode(id) ON DELETE CASCADE,
                PRIMARY KEY(term,event)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS episode_event ON episode_term(event);
        """)

    @staticmethod
    def _tokens(text):
        return set(re.findall(r"\w+", text.casefold()))

    def _append(self, task, actual, *, context="", source, expected=None,
                reason="", kind="note", verified=False, importance=None):
        if not task.strip() or not source.strip() or type(verified) is not bool:
            raise ValueError("Provide a task, source and Boolean verification flag")
        if importance is None:
            importance = 8 if expected is not None and actual != expected else 3
        if type(importance) is not int or not 0 <= importance <= 10:
            raise ValueError("Importance must be an integer from 0 to 10")
        event = self.db.execute("""
            INSERT INTO episode(kind,task,context,source,expected,actual,reason,
                                verified,importance,previous)
            VALUES(?,?,?,?,?,?,?,?,?,(SELECT max(id) FROM episode WHERE task=? AND kind=?))
        """, (kind, task, context, source, expected, actual, reason, verified,
              importance, task, kind)).lastrowid
        terms = self._tokens(" ".join([task, context, actual, reason]))
        self.db.executemany("INSERT INTO episode_term VALUES(?,?)",
                            ((term, event) for term in terms))
        return event

    def focus(self, goal, facts=(), constraints=()):
        """Replace volatile task context. Carry at most 64 items per category."""
        from itertools import islice
        self.context = {"goal": goal, "facts": tuple(islice(facts, 64)),
                        "constraints": tuple(islice(constraints, 64))}

    def remember(self, task, actual, **metadata):
        with self.db:
            event = self._append(task, actual, **metadata)
        self.working.append(event)
        return event

    def recall(self, query="", limit=10):
        terms = sorted(self._tokens(query))
        if len(terms) > 128 or not 1 <= limit <= 100:
            raise ValueError("Maximum 128 terms and 1 to 100 results")
        cursor = self.db.cursor()
        cursor.row_factory = sqlite3.Row
        if terms:
            marks = ",".join("?" for _ in terms)
            cursor.execute(f"""
                SELECT e.* FROM episode_term t JOIN episode e ON e.id=t.event
                WHERE t.term IN ({marks}) GROUP BY e.id
                ORDER BY count(*) DESC,e.importance DESC,e.id DESC LIMIT ?
            """, (*terms, limit))
        else:
            cursor.execute("SELECT * FROM episode ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in cursor]

    def reflect(self, task):
        """Consolidate verified outcomes per context, retaining prediction errors."""
        return self.db.execute("""
            SELECT context,expected,actual,count(*) AS support
            FROM episode WHERE verified=1 AND task=?
            GROUP BY context,expected,actual ORDER BY support DESC, max(id) DESC
        """, (task,)).fetchall()

    def forget(self, keep=1000):
        """Drop low-priority history outside the newest keep events."""
        if type(keep) is not int or keep < 0:
            raise ValueError("Invalid retention count")
        with self.db:
            removed = self.db.execute("""
                DELETE FROM episode WHERE importance<7 AND id IN
                (SELECT id FROM episode ORDER BY id DESC LIMIT -1 OFFSET ?)
            """, (keep,)).rowcount
        self.working = deque((event for event in self.working if self.db.execute(
            "SELECT 1 FROM episode WHERE id=?", (event,)).fetchone()), maxlen=16)
        return removed

"""Pillar 1: Persistent World & Episodic Memory (SQLite + Semantic + Graph, < 10 MB RAM)."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


DEFAULT_DB_PATH = Path("v149_data/world_memory.db")


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    # Include 3-char subword grams for typo/morphological resilience
    grams = [w[i : i + 3] for w in words if len(w) >= 4 for i in range(len(w) - 2)]
    return words + grams


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class WorldMemory:
    """Lightweight persistent episodic + semantic + knowledge-graph memory backed by SQLite."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    route TEXT NOT NULL,
                    code TEXT DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    error TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    object TEXT NOT NULL,
                    source TEXT DEFAULT 'user',
                    confidence REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def remember_episode(
        self,
        query: str,
        answer: str,
        route: str,
        code: str = "",
        verified: bool = False,
        error: str = "",
    ) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO episodes (query, answer, route, code, verified, error, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (query.strip(), answer.strip(), route, code, int(verified), error, ts),
            )
            return int(cur.lastrowid)

    def add_fact(
        self,
        subject: str,
        relation: str,
        obj: str,
        source: str = "user",
        confidence: float = 1.0,
    ) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO facts (subject, relation, object, source, confidence, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (subject.strip(), relation.strip(), obj.strip(), source, confidence, ts),
            )
            return int(cur.lastrowid)

    def recall(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Semantic + graph recall across past episodes and structured facts."""
        q_vec = Counter(_tokenize(query))
        q_words = set(re.findall(r"[a-zA-Z0-9_]{2,}", query.lower()))

        with self._tx() as conn:
            ep_rows = conn.execute(
                "SELECT id, query, answer, route, verified, created_at FROM episodes ORDER BY id DESC LIMIT 500"
            ).fetchall()
            fact_rows = conn.execute(
                "SELECT id, subject, relation, object, source, confidence FROM facts ORDER BY id DESC LIMIT 500"
            ).fetchall()

        scored_eps = []
        for r in ep_rows:
            text = f"{r['query']} {r['answer']}"
            score = _cosine(q_vec, Counter(_tokenize(text)))
            if r["verified"]:
                score *= 1.15
            if score > 0.08:
                scored_eps.append((score, dict(r)))
        scored_eps.sort(key=lambda x: x[0], reverse=True)

        scored_facts = []
        for r in fact_rows:
            text = f"{r['subject']} {r['relation']} {r['object']}"
            score = _cosine(q_vec, Counter(_tokenize(text)))
            if any(w in text.lower() for w in q_words):
                score = max(score, 0.25)
            if score > 0.08:
                scored_facts.append((score, dict(r)))
        scored_facts.sort(key=lambda x: x[0], reverse=True)

        return {
            "episodes": [e for _, e in scored_eps[:top_k]],
            "facts": [f for _, f in scored_facts[:top_k]],
        }

    def stats(self) -> dict[str, int]:
        with self._tx() as conn:
            eps = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            ver = conn.execute("SELECT COUNT(*) FROM episodes WHERE verified = 1").fetchone()[0]
            facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        return {"episodes": int(eps), "verified_episodes": int(ver), "facts": int(facts)}

    def export_verified_traces(self, out_path: Path | str) -> int:
        """Export verified episodes to JSONL for Pillar 4 sleep consolidation."""
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT query, answer, route, created_at FROM episodes WHERE verified = 1 ORDER BY id ASC"
            ).fetchall()
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                {
                    "question": r["query"],
                    "answer": r["answer"],
                    "source": r["route"],
                    "timestamp": r["created_at"],
                },
                ensure_ascii=False,
            )
            for r in rows
        ]
        dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return len(lines)

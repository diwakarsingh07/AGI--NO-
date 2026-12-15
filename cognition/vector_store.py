"""Bounded-memory, exact cosine search over persistent float32 passage vectors."""

import hashlib
import heapq
from pathlib import Path


def model_key(folder):
    h = hashlib.sha256()
    root = Path(folder)
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix in {
            ".json",
            ".txt",
            ".safetensors",
            ".model",
        }:
            h.update(path.name.encode())
            with path.open("rb") as f:
                while chunk := f.read(1048576):
                    h.update(chunk)
    return h.hexdigest()


class Vectors:
    def __init__(self, db, scope, key, encoder):
        self.db, self.scope, self.key, self.encoder = db, scope, key, encoder
        db.execute("""CREATE TABLE IF NOT EXISTS research_vector(
            scope TEXT, model TEXT, source TEXT, vector BLOB,
            PRIMARY KEY(scope,model,source)) WITHOUT ROWID""")

    @classmethod
    def local(cls, db, scope, folder):
        from neural.contextual import SentenceSearch

        return cls(db, scope, model_key(folder), SentenceSearch(folder))

    def build(self):
        # Each batch commits only while its page IDs and text are still current.
        count = 0
        while True:
            rows = self.db.execute(
                """SELECT source,body FROM research_pages p
                WHERE scope=? AND NOT EXISTS(SELECT 1 FROM research_vector v
                WHERE v.scope=p.scope AND v.model=? AND v.source=p.source) LIMIT 128""",
                (self.scope, self.key),
            ).fetchall()
            if not rows:
                return count
            import numpy as np

            matrix = np.asarray(self.encoder.encode([s for _, s in rows]), dtype="<f4")
            if (
                matrix.ndim != 2
                or len(matrix) != len(rows)
                or not np.isfinite(matrix).all()
            ):
                raise ValueError("Invalid sentence embedding")
            with self.db:
                for (source, body), v in zip(rows, matrix, strict=True):
                    norm = np.linalg.norm(v)
                    if not norm:
                        raise ValueError("Zero sentence vector")
                    count += self.db.execute(
                        """INSERT OR IGNORE INTO research_vector
                        SELECT scope,?,source,? FROM research_pages
                        WHERE scope=? AND source=? AND body=?""",
                        (
                            self.key,
                            (v / norm).astype("<f4").tobytes(),
                            self.scope,
                            source,
                            body,
                        ),
                    ).rowcount

    def search(self, question, k=5):
        import numpy as np

        missing = self.db.execute(
            """SELECT 1 FROM research_pages p WHERE p.scope=? AND
             NOT EXISTS(SELECT 1 FROM research_vector v WHERE v.scope=p.scope AND v.model=? AND v.source=p.source)
             LIMIT 1""",
            (self.scope, self.key),
        ).fetchone()
        if missing:
            raise ValueError(
                "Incomplete embedding index. Run research SCOPE embed ENCODER first."
            )
        query = np.asarray(self.encoder.encode([question])[0], dtype="<f4")
        if not np.isfinite(query).all() or not np.linalg.norm(query):
            return []
        cur = self.db.execute(
            """SELECT p.source,v.vector FROM research_pages p JOIN research_vector v
            ON v.scope=p.scope AND v.source=p.source WHERE p.scope=? AND v.model=?""",
            (self.scope, self.key),
        )
        best = []
        while rows := cur.fetchmany(256):
            data = np.frombuffer(b"".join(v for _, v in rows), dtype="<f4").reshape(
                len(rows), len(query)
            )
            scores = data @ query
            best = heapq.nlargest(
                k, best + [(float(score), r[0]) for score, r in zip(scores, rows)]
            )
        if not best:
            return []
        marks = ",".join("?" for _ in best)
        result = dict(
            self.db.execute(
                "SELECT source,body FROM research_pages WHERE scope=? AND source IN ("
                + marks
                + ")",
                (self.scope, *(s for _, s in best)),
            )
        )
        return [(s, result[s]) for _, s in best if s in result]


def fuse(*lists, k=5):
    scores = {}
    for group in lists:
        for rank, item in enumerate(group, 1):
            scores[item] = scores.get(item, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]

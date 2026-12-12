"""Sparse cosine lookup on SQLite postings."""
import math


def nearest(db, terms, limit=8):
    terms = sorted(set(terms))
    if len(terms) > 512 or limit < 1:
        raise ValueError("Use at most 512 query terms and a positive result limit")
    if not terms:
        return []
    marks = ",".join("?" for _ in terms)
    return db.execute(f"""
        SELECT n.id,n.verbatim,SUM(t.weight)/? AS similarity
        FROM ax_term t JOIN ax_node n ON t.node=n.id
        WHERE t.term IN ({marks}) AND n.kind='axiom'
        GROUP BY n.id ORDER BY similarity DESC,n.id LIMIT ?
    """, (math.sqrt(len(terms)), *terms, limit)).fetchall()

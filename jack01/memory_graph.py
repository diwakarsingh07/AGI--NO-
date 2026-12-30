"""Track 3 (T026-T030): Multi-hop fact graph, contradiction resolver, auto-fact extraction & compaction."""
from __future__ import annotations

import re
from collections import deque
from typing import Any

from v151.memory import WorldMemory


def resolve_fact(mem: WorldMemory, subject: str, relation: str, obj: str, source: str = "user") -> dict[str, Any]:
    """T027: Insert a fact and supersede any older conflicting object for (subject, relation)."""
    with mem._tx() as conn:
        existing = conn.execute(
            "SELECT id, object FROM facts WHERE LOWER(subject)=LOWER(?) AND LOWER(relation)=LOWER(?)",
            (subject.strip(), relation.strip()),
        ).fetchall()
        superseded = [dict(r) for r in existing if r["object"].strip().lower() != obj.strip().lower()]
        if superseded:
            conn.execute(
                "DELETE FROM facts WHERE LOWER(subject)=LOWER(?) AND LOWER(relation)=LOWER(?)",
                (subject.strip(), relation.strip()),
            )
    fid = mem.add_fact(subject, relation, obj, source=source)
    return {"fact_id": fid, "superseded_count": len(superseded), "superseded": superseded}


def infer_chain(mem: WorldMemory, start_subject: str, max_hops: int = 3) -> list[dict[str, Any]]:
    """T026: BFS multi-hop reasoning across stored (subject, relation, object) facts."""
    with mem._tx() as conn:
        rows = [dict(r) for r in conn.execute("SELECT subject, relation, object FROM facts").fetchall()]

    adj: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        adj.setdefault(r["subject"].strip().lower(), []).append((r["relation"].strip(), r["object"].strip()))

    paths: list[dict[str, Any]] = []
    q: deque[tuple[str, list[str]]] = deque([(start_subject.strip().lower(), [start_subject.strip()])])
    visited = {start_subject.strip().lower()}

    while q:
        cur, trail = q.popleft()
        depth = len(trail) // 2
        if depth >= max_hops:
            continue
        for rel, obj in adj.get(cur, []):
            new_trail = trail + [rel, obj]
            if len(new_trail) >= 5:  # at least 2 hops: A -> r1 -> B -> r2 -> C
                paths.append({"start": trail[0], "end": obj, "hops": (len(new_trail) - 1) // 2, "chain": new_trail})
            nxt = obj.lower()
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, new_trail))
    return paths


def extract_user_facts(mem: WorldMemory, text: str) -> list[int]:
    """T028: Auto-extract simple user identity/preference facts from chat."""
    ids: list[int] = []
    patterns = [
        (r"(?i)\bi am (?:your |the )?([a-zA-Z0-9_ ]{2,30})\b", "user", "is"),
        (r"(?i)\bmy name is ([a-zA-Z0-9_ ]{2,30})\b", "user", "name_is"),
        (r"(?i)\bi (?:live in|am from) ([a-zA-Z0-9_ ]{2,30})\b", "user", "location"),
        (r"(?i)\bi (?:like|prefer|love) ([a-zA-Z0-9_ ]{2,35})\b", "user", "prefers"),
    ]
    for pat, subj, rel in patterns:
        m = re.search(pat, text.strip())
        if m:
            val = m.group(1).strip(" .,!?")
            res = resolve_fact(mem, subj, rel, val, source="chat_auto")
            ids.append(res["fact_id"])
    return ids


def compact_episodes(mem: WorldMemory, keep_last: int = 200) -> int:
    """T030: Archive/prune oldest unverified episodes beyond `keep_last`."""
    with mem._tx() as conn:
        rows = conn.execute(
            "SELECT id FROM episodes WHERE verified = 0 ORDER BY id DESC LIMIT -1 OFFSET ?",
            (keep_last,),
        ).fetchall()
        if not rows:
            return 0
        ids = [(r["id"],) for r in rows]
        conn.executemany("DELETE FROM episodes WHERE id = ?", ids)
        return len(ids)

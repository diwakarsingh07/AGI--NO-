"""Predict a distribution over observations for an action or action sequence."""
from collections import defaultdict


def predict(graph, state, action):
    rows = graph.db.execute("""
        SELECT d.label,e.count FROM edge e JOIN symbol d ON d.id=e.dst
        WHERE e.src=? AND e.action=?
    """, (graph.lookup(state), graph.lookup(action))).fetchall()
    total = sum(n for _, n in rows)
    return {name:n/total for name,n in rows}


def rollout(graph, state, actions, limit=256):
    distribution = {state:1.0}
    for action in actions:
        updated = defaultdict(float)
        for current, prob in distribution.items():
            for outcome, chance in predict(graph, current, action).items():
                updated[outcome] += prob*chance
        distribution = dict(sorted(updated.items(), key=lambda item:-item[1])[:limit])
    return {"outcomes":distribution, "unknown_mass":max(0.0, 1-sum(distribution.values()))}

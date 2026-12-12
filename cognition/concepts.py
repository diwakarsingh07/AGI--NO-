"""Finite hypothesis space for controlled, deterministic Boolean experiments."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations, product


@dataclass(frozen=True, order=True)
class Concept:
    target: int
    value: int
    conditions: tuple

    def predict(self, state):
        if any(state[i] != value for i, value in self.conditions):
            return state
        return state[:self.target] + str(self.value) + state[self.target+1:]

    @property
    def shape(self):
        """Abstract over sensor names and positions, retaining guard polarity."""
        return (self.value, tuple(sorted(v for _, v in self.conditions)))

    def describe(self, fields):
        return {"set": fields[self.target], "value": self.value,
                "when": {fields[i]: int(v) for i, v in self.conditions}}


def hypotheses(width):
    for target in range(width):
        others = [i for i in range(width) if i != target]
        for size in range(min(2, width-1)+1):
            for indices in combinations(others, size):
                for bits in product("01", repeat=size):
                    for value in (0, 1):
                        yield Concept(target, value, tuple(zip(indices, bits)))


def next_probe(candidates, width, prior):
    """Choose a reset state separating as much weighted hypothesis mass as possible."""
    if len(candidates) < 2:
        return None
    weights = [1 + prior[c.shape] for c in candidates]
    best_score = None
    best = None
    for n in range(1 << width):
        state = format(n, f"0{width}b")
        buckets = {}
        for rule, weight in zip(candidates, weights):
            outcome = rule.predict(state)
            buckets[outcome] = buckets.get(outcome, 0) + weight
        score = sum(mass*mass for mass in buckets.values())
        if best_score is None or score < best_score:
            best_score = score
            best = state
    return best


def compose(rules, start, goal):
    """Breadth-first search over predicted states, without running actions."""
    queue = deque([start])
    parent = {start: None}
    while queue:
        state = queue.popleft()
        if state == goal:
            steps = []
            while parent[state] is not None:
                previous, action = parent[state]
                steps.append({"action": action, "expected": state})
                state = previous
            return steps[::-1]
        for action, rule in sorted(rules.items()):
            outcome = rule.predict(state)
            if outcome not in parent:
                parent[outcome] = state, action
                queue.append(outcome)
    return None

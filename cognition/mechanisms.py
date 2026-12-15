"""Exact finite hypothesis sets for small, ordered binary structural models.

A function is represented once, by its essential arguments and its local
truth table. Row index bit j is argument j. A bit in a version space
corresponds to one such function, never to a confidence estimate.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations, product


def bits(row, n):
    return tuple(row >> i & 1 for i in range(n))


def pack(values):
    return sum(x << i for i, x in enumerate(values))


def project(row, parents):
    return pack(row >> j & 1 for j in parents)


def essential(table, n):
    return all(
        any((table >> i ^ table >> (i ^ (1 << j))) & 1 for i in range(1 << n))
        for j in range(n)
    )


@lru_cache(maxsize=300)
def concept(table, n):
    """Permutation-invariant function identifier, preserving polarity."""
    forms = (
        pack((table >> project(i, order)) & 1 for i in range(1 << n))
        for order in permutations(range(n))
    )
    return f"{n}:{min(forms):x}"


@dataclass(frozen=True)
class Space:
    # Index i in functions is bit i of each mask in columns.
    functions: tuple
    columns: tuple
    families: dict
    all: int


@lru_cache(maxsize=18)
def space(n, degree):
    if not 1 <= n <= 6 or not 1 <= degree <= 3:
        raise ValueError("Expected 1..6 predictors and degree 1..3")
    functions = []
    cols = [0] * (1 << n)
    families = {}
    for size in range(min(degree, n) + 1):
        tables = [t for t in range(1 << (1 << size)) if essential(t, size)]
        for parents in combinations(range(n), size):
            indexes = [project(i, parents) for i in range(1 << n)]
            for t in tables:
                flag = 1 << len(functions)
                functions.append((parents, t))
                key = concept(t, size)
                families[key] = families.get(key, 0) | flag
                for i, k in enumerate(indexes):
                    if t >> k & 1:
                        cols[i] |= flag
    return Space(tuple(functions), tuple(cols), families, (1 << len(functions)) - 1)


def choices(mask, column):
    if not mask:
        raise ValueError("Empty mechanism space")
    if mask & column:
        if mask & ~column:
            return (0, 1)
        return (1,)
    return (0,)


def records(names, row):
    return dict(zip(names, bits(row, len(names)), strict=True))


def validate(row, names, complete=False):
    if (
        not isinstance(row, dict)
        or not row.keys() <= set(names)
        or (complete and len(row) != len(names))
        or any(type(v) != int or v not in (0, 1) for v in row.values())
    ):
        raise ValueError("Expected named binary values matching the world schema")


class InconsistentEvidence(ValueError):
    """No model at the configured ceiling can fit all observations."""


class World:
    """Known variable order, unknown parent sets and deterministic functions."""

    def __init__(self, controls, nodes, degree=2, prior=None, ceiling=None):
        if not all(isinstance(x, list) and x for x in (controls, nodes)):
            raise ValueError("Supply controls and ordered nodes")
        names = controls + nodes
        if (
            len(names) > 7
            or not all(
                isinstance(x, str) and x.isidentifier() and len(x) <= 40 for x in names
            )
            or len({x.casefold() for x in names}) != len(names)
        ):
            raise ValueError("Use up to seven distinct identifiers")
        if type(degree) != int or degree not in (1, 2, 3):
            raise ValueError("Choose one to three direct causes")
        self.ceiling = degree if ceiling is None else ceiling
        if type(self.ceiling) != int or not degree <= self.ceiling <= 3:
            raise ValueError("Invalid search ceiling")
        self.controls, self.nodes, self.degree = tuple(controls), tuple(nodes), degree
        self.names = tuple(names)
        self.spaces = {
            k: space(len(controls) + i, self.ceiling) for i, k in enumerate(nodes)
        }
        self.live = {k: s.all for k, s in self.spaces.items()}
        self.prior = dict(prior or {})
        if not self.prior.keys() <= self.spaces.keys() or any(
            not isinstance(v, str) or v not in self.spaces[k].families
            for k, v in self.prior.items()
        ):
            raise ValueError("Incompatible transferred concept")
        self.events = []

    def observe(self, inputs, forced, outputs):
        validate(inputs, self.controls, True)
        validate(forced, self.nodes)
        validate(outputs, self.nodes, True)
        if any(outputs[k] != v for k, v in forced.items()):
            raise ValueError("Observation violates intervention")
        updated = self.live.copy()
        row = pack(inputs[k] for k in self.controls)
        for i, k in enumerate(self.nodes, len(self.controls)):
            if k not in forced:
                ones = self.spaces[k].columns[row]
                updated[k] &= ones if outputs[k] else ~ones
                if not updated[k]:
                    raise InconsistentEvidence(
                        f"Inconsistent evidence or insufficient parent limit at {k}"
                    )
            row |= outputs[k] << i
        # Spaces are ordered by arity. Keep wider alternatives alive even
        # when every simpler candidate agrees on the next observation.
        while self.degree < self.ceiling and any(
            not (updated[k] & space(i, self.degree).all)
            for i, k in enumerate(self.nodes, len(self.controls))
        ):
            self.degree += 1
        self.live = updated
        self.events.append([dict(inputs), dict(forced), dict(outputs)])

    def borrowed(self, key):
        if key not in self.prior:
            return 0
        return self.live[key] & self.spaces[key].families[self.prior[key]]

    def explain(self):
        result = {}
        for k, mask in self.live.items():
            info = {"candidates": mask.bit_count()}
            if k in self.prior:
                info["compatible_imports"] = self.borrowed(k).bit_count()
            if mask.bit_count() == 1:
                deps, t = self.spaces[k].functions[mask.bit_length() - 1]
                info.update(
                    parents=[self.names[j] for j in deps],
                    concept=concept(t, len(deps)),
                    table=list(bits(t, 1 << len(deps))),
                )
            result[k] = info
        return result

    def possible(self, inputs, forced, *, borrow=False):
        """Enumerate possible worlds for a single intervention, preserving correlations."""
        validate(inputs, self.controls)
        validate(forced, self.nodes)
        rows = {
            pack(x)
            for x in product(
                *[(inputs[k],) if k in inputs else (0, 1) for k in self.controls]
            )
        }
        for i, k in enumerate(self.nodes, len(self.controls)):
            mask = self.borrowed(k) if borrow and k in self.prior else self.live[k]
            if not mask and k not in forced:
                return set()
            cols = self.spaces[k].columns
            rows = {
                row | (v << i)
                for row in rows
                for v in ((forced[k],) if k in forced else choices(mask, cols[row]))
            }
        return rows

    def predict(self, inputs, forced=None):
        forced = {} if forced is None else forced

        def summarize(rows):
            result = {}
            for i, k in enumerate(self.names):
                vals = {r >> i & 1 for r in rows}
                result[k] = vals.pop() if len(vals) == 1 else "UNKNOWN"
            return result

        result = {"local": summarize(self.possible(inputs, forced))}
        if self.prior:
            rows = self.possible(inputs, forced, borrow=True)
            result["conditional_on_import"] = summarize(rows) if rows else "refuted"
        return result

    def effect(self, inputs, cause, outcome):
        """Compare do(cause=0) and do(cause=1) under the SAME mechanism choices."""
        validate(inputs, self.controls, True)
        if cause not in self.nodes or outcome not in self.nodes or cause == outcome:
            raise ValueError("Use two distinct nodes")
        start = pack(inputs[k] for k in self.controls)
        pairs = {(start, start)}
        for i, k in enumerate(self.nodes, len(self.controls)):
            if k == cause:
                pairs = {(a, b | (1 << i)) for a, b in pairs}
                continue
            next_pairs = set()
            cols = self.spaces[k].columns
            for a, b in pairs:
                for v in choices(self.live[k], cols[a]):
                    shared = self.live[k] & (cols[a] if v else ~cols[a])
                    for u in choices(shared, cols[b]):
                        next_pairs.add((a | (v << i), b | (u << i)))
            pairs = next_pairs
            if k == outcome:
                deltas = sorted({((b >> i) & 1) - ((a >> i) & 1) for a, b in pairs})
                return {"possible_deltas": deltas, "identified": len(deltas) == 1}
        raise ValueError("Unknown outcome")

    def plan(self, start, goals):
        """Minimize the number of changed controls. Never force a goal node."""
        validate(start, self.controls, True)
        validate(goals, self.nodes)
        if not goals:
            raise ValueError("Supply at least one goal")
        possible = False
        for size in range(len(start) + 1):
            for change in combinations(self.controls, size):
                inputs = {k: v ^ int(k in change) for k, v in start.items()}
                rows = self.possible(inputs, {})
                wins = [
                    all((row >> self.names.index(k) & 1) == v for k, v in goals.items())
                    for row in rows
                ]
                if all(wins):
                    return {
                        "status": "robust",
                        "change": list(change),
                        "inputs": inputs,
                    }
                possible |= any(wins)
        return {"status": "uncertain" if possible else "unreachable"}

    def worst_remaining(self, index, row):
        """Largest surviving joint hypothesis count over possible oracle replies."""
        weights = {row: 1}
        for i, key in enumerate(self.nodes):
            if i < index:
                weights = {
                    r: v * self.live[key].bit_count() for r, v in weights.items()
                }
                continue
            nxt = {}
            for r, weight in weights.items():
                mask = self.live[key]
                ones = (mask & self.spaces[key].columns[r]).bit_count()
                zeros = mask.bit_count() - ones
                if zeros:
                    nxt[r] = weight * zeros
                if ones:
                    nxt[r | (1 << (len(self.controls) + i))] = weight * ones
            weights = nxt
        return max(weights.values())

    def experiment(self, allowed=None, *, joint=True):
        """Maximize the smaller partition, first within a transferred family.

        Clamp earlier nodes so each selectable experiment addresses a known
        parent assignment. Later nodes remain observable at no extra cost.
        """
        best = None
        for i, k in enumerate(self.nodes):
            local = self.live[k]
            prior = self.borrowed(k)
            simple = local & space(len(self.controls) + i, self.degree).all
            if local.bit_count() == 1:
                continue
            for row, col in enumerate(self.spaces[k].columns):
                if allowed is not None and (k, row) not in allowed:
                    continue
                a = min((local & col).bit_count(), (local & ~col).bit_count())
                if not a:
                    continue
                b = min((prior & col).bit_count(), (prior & ~col).bit_count())
                c = min((simple & col).bit_count(), (simple & ~col).bit_count())
                remaining = (
                    self.worst_remaining(i, row) if joint and len(self.nodes) > 1 else 0
                )
                score = (b, -remaining, c, a, -i, -row)
                if best is None or score > best[0]:
                    best = (
                        score,
                        {
                            "target": k,
                            "inputs": records(self.controls, row),
                            "force": records(self.nodes[:i], row >> len(self.controls)),
                            "minimum_eliminated": a,
                        },
                    )
        return best[1] if best else None

    def investigate(self, oracle, budget, allowed=None, *, joint=True):
        if type(budget) != int or not 0 <= budget <= 128:
            raise ValueError("Probe budget must be 0..128")
        used = 0
        for _ in range(budget):
            probe = self.experiment(allowed, joint=joint)
            if not probe:
                break
            x, z = probe["inputs"], probe["force"]
            self.observe(x, z, oracle(dict(x), dict(z)))
            used += 1
        return used

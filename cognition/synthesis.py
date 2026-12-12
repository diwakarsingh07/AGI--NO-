"""Bounded bottom-up circuit induction over bit-packed observation columns."""

from dataclasses import dataclass
from itertools import permutations
from operator import and_, or_, xor

OPS = {"and": and_, "or": or_, "xor": xor}


class SearchLimit(ValueError):
    """The specified search did not yield a complete transition model."""


def columns(strings):
    return [int("".join(bits), 2) for bits in zip(*strings, strict=True)]


def evaluate(expr, inputs, mask):
    if isinstance(expr, int):
        return inputs[expr]
    if expr in ("0", "1"):
        return mask if expr == "1" else 0
    op, *children = expr
    args = [evaluate(child, inputs, mask) for child in children]
    if op == "not":
        return mask ^ args[0]
    return OPS[op](*args)


def bind(expr, mapping):
    """Substitute sensor references. Operands are data, never executable text."""
    if isinstance(expr, int):
        return mapping[expr]
    if isinstance(expr, str):
        return expr
    return (expr[0], *(bind(child, mapping) for child in expr[1:]))


def leaves(expr):
    if isinstance(expr, int):
        yield expr
    elif isinstance(expr, (tuple, list)):
        for child in expr[1:]:
            yield from leaves(child)


def fragments(outputs):
    """Lift nested computations into functions with positional parameters."""
    seen = set()

    def walk(expr):
        if not isinstance(expr, (tuple, list)):
            return
        args = list(dict.fromkeys(leaves(expr)))
        if 2 <= len(args) <= 4 and any(isinstance(c, (tuple, list)) for c in expr[1:]):
            template = bind(expr, {arg: i for i, arg in enumerate(args)})
            # Cap expansion when a feature is transferred across many generations.
            if len(repr(template)) <= 160 and template not in seen:
                seen.add(template)
                yield template
        for child in expr[1:]:
            yield from walk(child)

    for root in outputs:
        yield from walk(root)


def diagram(outputs, fields):
    """Give repeated subexpressions a single definition in a dependency DAG."""
    nodes = []
    ids = {}

    def visit(expr):
        if isinstance(expr, int):
            lag, idx = divmod(expr, len(fields))
            return {"field": fields[idx], "lag": lag}
        if isinstance(expr, str):
            return {"constant": int(expr)}
        key = repr(expr)
        if key not in ids:
            operands = [visit(child) for child in expr[1:]]
            ids[key] = len(nodes)
            nodes.append({"id": ids[key], "op": expr[0], "inputs": operands})
        return {"ref": ids[key]}

    return {
        "features": nodes,
        "outputs": dict(zip(fields, map(visit, outputs), strict=True)),
    }


def flatten(state):
    # History strings are oldest first. Index zero always points to the present.
    return "".join(reversed(state.split("/")))


@dataclass(frozen=True)
class Circuit:
    outputs: tuple
    depth: int

    def predict(self, state):
        inputs = tuple(map(int, flatten(state)))
        return "".join(str(evaluate(expr, inputs, 1)) for expr in self.outputs)


def synthesize(rows, templates=(), max_cost=5, budget=120000):
    """Match all output columns. Keep one cheapest expression per training signature."""
    if not 0 <= max_cost <= 10 or not 1 <= budget <= 500000:
        raise ValueError("Use cost 0..10 and budget 1..500000")
    inputs = columns([flatten(state) for state, _ in rows])
    targets = columns([outcome for _, outcome in rows])
    mask = (1 << len(rows)) - 1
    missing = set(targets)
    layers = [[] for _ in range(max_cost + 1)]
    bank = {}
    attempts = 0
    reused = set()

    def add(bits, expr, cost):
        nonlocal attempts
        if attempts >= budget:
            raise SearchLimit(f"Candidate budget exhausted after {attempts} attempts")
        attempts += 1
        if bits in bank:
            return
        bank[bits] = expr
        layers[cost].append(bits)
        missing.discard(bits)

    for i, bits in enumerate(inputs):
        add(bits, i, 0)
    add(0, "0", 0)
    add(mask, "1", 0)

    for cost in range(1, max_cost + 1):
        if not missing:
            break
        if cost == 1:
            # Limit imported templates so the base search still gets a turn.
            stop = min(4096, budget // 4)
            for template in templates:
                arity = len(set(leaves(template)))
                for binding in permutations(range(len(inputs)), arity):
                    if attempts >= stop or not missing:
                        break
                    expr = bind(template, binding)
                    bits = evaluate(expr, inputs, mask)
                    if bits not in bank:
                        reused.add(expr)
                    add(bits, expr, cost)
        for bits in layers[cost - 1]:
            if not missing:
                break
            add(mask ^ bits, ("not", bank[bits]), cost)
        for left_cost in range((cost - 1) // 2 + 1):
            right_cost = cost - 1 - left_cost
            for left in layers[left_cost]:
                if not missing:
                    break
                for right in layers[right_cost]:
                    if not missing:
                        break
                    if left_cost == right_cost and left >= right:
                        continue
                    for name, operation in OPS.items():
                        add(
                            operation(left, right),
                            (name, bank[left], bank[right]),
                            cost,
                        )
                        if not missing:
                            break
    if missing:
        raise SearchLimit(f"No fit at cost {max_cost} after {attempts} candidates")
    outputs = tuple(bank[bits] for bits in targets)

    def used(expr):
        if isinstance(expr, tuple):
            if expr in reused:
                return {expr}
            return set().union(*(used(child) for child in expr[1:]))
        return set()

    width = len(outputs)
    depth = max((i // width + 1 for expr in outputs for i in leaves(expr)), default=1)
    stats = {
        "attempts": attempts,
        "signatures": len(bank),
        "reused_features": len(set().union(*(used(expr) for expr in outputs))),
    }
    return Circuit(outputs, depth), stats


def decision_tree(indices, table):
    """Shannon expansion with equal-branch elimination and constant folding."""
    if len(set(table.values())) == 1:
        return next(iter(table.values()))
    left, right = [
        decision_tree(indices[1:], {k[1:]: v for k, v in table.items() if k[0] == bit})
        for bit in "01"
    ]
    test = indices[0]
    if left == right:
        return left
    if left == "0":
        return test if right == "1" else ("and", test, right)
    if right == "0":
        return ("not", test) if left == "1" else ("and", ("not", test), left)
    if left == "1":
        return ("or", ("not", test), right)
    if right == "1":
        return ("or", test, left)
    return ("or", ("and", ("not", test), left), ("and", test, right))


def factorize(rows, budget=120000):
    """Find smallest fully covered input projections determining each output bit."""
    from itertools import combinations

    if not 1 <= budget <= 500000:
        raise ValueError("Use budget 1..500000")
    inputs = [flatten(x) for x, _ in rows]
    width = len(rows[0][1])
    targets = columns([y for _, y in rows])
    mask = (1 << len(rows)) - 1
    missing = set(targets)
    bank = {}
    attempts = 0
    for size in range(min(6, len(inputs[0]), len(rows).bit_length() - 1) + 1):
        for indices in combinations(range(len(inputs[0])), size):
            if attempts >= budget:
                raise SearchLimit("Projection search budget exhausted")
            attempts += 1
            groups = {}
            for row, state in enumerate(inputs):
                key = tuple(state[i] for i in indices)
                groups[key] = groups.get(key, 0) | (1 << (len(inputs) - 1 - row))
            if len(groups) != 1 << size:
                continue
            for target in tuple(missing):
                if any(
                    bits & target and bits & (mask ^ target) for bits in groups.values()
                ):
                    continue
                table = {
                    key: "1" if bits & target else "0" for key, bits in groups.items()
                }
                bank[target] = decision_tree(indices, table)
                missing.remove(target)
            if not missing:
                outputs = tuple(bank[t] for t in targets)
                depth = max(
                    (i // width + 1 for expr in outputs for i in leaves(expr)),
                    default=1,
                )
                return Circuit(outputs, depth), {
                    "attempts": attempts,
                    "max_projection": size,
                    "reused_features": 0,
                }
    raise SearchLimit("No fully covered deterministic projection with up to six inputs")

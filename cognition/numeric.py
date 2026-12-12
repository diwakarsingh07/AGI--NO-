"""Bottom-up integer feature discovery. A program is an operator tree, never Python code."""

import operator

OPERATORS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "minimum": min,
    "maximum": max,
}


def calculate(expr, values):
    if isinstance(expr, dict) and set(expr) == {"constant"} and type(expr["constant"]) is int:
        return expr["constant"]
    if isinstance(expr, int):
        return values[expr]
    if expr == "zero":
        return 0
    op, left, right = expr
    return OPERATORS[op](calculate(left, values), calculate(right, values))


def render(expr, names):
    if isinstance(expr, dict) and set(expr) == {"constant"} and type(expr["constant"]) is int:
        return str(expr["constant"])
    if isinstance(expr, int):
        return names[expr]
    if expr == "zero":
        return "0"
    op, left, right = expr
    return f"{op}({render(left, names)}, {render(right, names)})"


def discover(samples, max_cost=4, budget=25000):
    """Retain the cheapest representative of each vector of observed values."""
    if not samples or not 1 <= max_cost <= 6 or not 1 <= budget <= 50000:
        raise ValueError("Supply observations and a bounded search")
    targets = tuple(y for _, y in samples)
    layers = [[] for _ in range(max_cost + 1)]
    bank = {}
    columns = zip(*(values for values, _ in samples), strict=True)
    for i, col in enumerate(columns):
        bank.setdefault(col, i)
    bank.setdefault((0,) * len(samples), "zero")
    layers[0] = list(bank)
    if targets in bank:
        return bank[targets]
    attempts = 0
    for cost in range(1, max_cost + 1):
        for i in range(cost):
            j = cost - 1 - i
            for a in layers[i]:
                for b in layers[j]:
                    for op, fn in OPERATORS.items():
                        if op != "subtract" and (i > j or (i == j and a > b)):
                            continue
                        attempts += 1
                        if attempts > budget:
                            return None
                        result = tuple(map(fn, a, b))
                        if result in bank:
                            continue
                        tree = (op, bank[a], bank[b])
                        if result == targets:
                            return tree
                        bank[result] = tree
                        layers[cost].append(result)
    return None


def remap(expr, order):
    if isinstance(expr, dict) and set(expr) == {"constant"} and type(expr["constant"]) is int:
        return expr
    if isinstance(expr, int):
        return order[expr]
    if expr == "zero":
        return expr
    op, left, right = expr
    return (op, remap(left, order), remap(right, order))


def transfer(library, train):
    """Search for compatible input bindings using only training observations."""
    from itertools import permutations

    width = len(train[0][0])
    for name, arity, tree in library:
        if tree is None or arity > width:
            continue
        for order in permutations(range(width), arity):
            candidate = remap(tree, order)
            if all(calculate(candidate, x) == y for x, y in train):
                return name, candidate
    return None, None

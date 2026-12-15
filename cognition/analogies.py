"""Finite Boolean program search and role alignment. Row i represents mask i."""

from functools import lru_cache
from itertools import permutations


@lru_cache(maxsize=2)
def programs(n):
    if n not in (3, 4):
        raise ValueError("Use three or four binary fields")
    full = (1 << (1 << n)) - 1
    bank = {sum(((i >> j) & 1) << i for i in range(1 << n)): f"x{j}" for j in range(n)}
    layers = [list(bank)]
    for cost in range(1, 4):
        layer = {}
        for a in layers[-1]:
            layer.setdefault(full ^ a, f"~{bank[a]}")
        for i in range(cost):
            for a in layers[i]:
                for b in layers[cost - 1 - i]:
                    if a > b:
                        continue
                    for v, op in ((a & b, "&"), (a | b, "|"), (a ^ b, "^")):
                        layer.setdefault(v, f"({bank[a]} {op} {bank[b]})")
        layers.append([v for v in layer if v not in bank])
        for v in layers[-1]:
            bank[v] = layer[v]
    return tuple(bank.items())


def encode(fields, row):
    if (
        not isinstance(row, dict)
        or row.keys() != set(fields)
        or any(type(x) != int or x not in (0, 1) for x in row.values())
    ):
        raise ValueError("Expected exactly the declared fields with integer bits")
    return sum(row[k] << i for i, k in enumerate(fields))


def observations(fields, rows):
    if not isinstance(rows, list) or len(rows) > 1 << len(fields):
        raise ValueError("Invalid demonstrations")
    mask = values = 0
    for pair in rows:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected [record, bit]")
        row, v = pair
        bit = 1 << encode(fields, row)
        if mask & bit or type(v) != int or v not in (0, 1):
            raise ValueError("Duplicate record or invalid label")
        mask |= bit
        if v:
            values |= bit
    return mask, values


@lru_cache(maxsize=2)
def alignments(n):
    return tuple(
        (
            p,
            tuple(
                sum(((r >> j) & 1) << i for i, j in enumerate(p)) for r in range(1 << n)
            ),
        )
        for p in permutations(range(n))
    )


def fit(n, source, target):
    sm, sv = source
    tm, tv = target
    out = {}
    for table, expr in programs(n):
        if table & sm != sv:
            continue
        for p, indices in alignments(n):
            mapped = sum(((table >> j) & 1) << i for i, j in enumerate(indices))
            if mapped & tm == tv:
                out.setdefault(mapped, (expr, p))
    return out


def predict(tables, index):
    votes = {(k >> index) & 1 for k in tables}
    return votes.pop() if len(votes) == 1 else "UNKNOWN"


def transfer(data):
    if not isinstance(data, dict):
        raise ValueError("Expected transfer object")  # noqa: TRY004 - CLI validation
    a, b = data.get("source"), data.get("target")
    for names in (a, b):
        if (
            not isinstance(names, list)
            or len(names) not in (3, 4)
            or not all(isinstance(k, str) and k.isidentifier() for k in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Expected 3 or 4 unique field names")
    if len(a) != len(b) or not data.get("examples"):
        raise ValueError("Supply equal widths and source examples")
    src = observations(a, data["examples"])
    dst = observations(b, data.get("support", []))
    query = encode(b, data.get("query"))
    tables = fit(len(a), src, dst)
    cm, cv = observations(b, data.get("checks", []))
    if cm & dst[0] or (cm | dst[0]) & (1 << query):
        raise ValueError("Keep support, checks and query disjoint")
    tables = {k: v for k, v in tables.items() if k & cm == cv}
    answer = predict(tables, query)
    result = {
        "answer": answer,
        "assumption": "Shared Boolean function up to field permutation",
        "functions": len(tables),
        "status": "inconsistent"
        if not tables
        else "ambiguous"
        if answer == "UNKNOWN"
        else "consensus",
    }
    if tables:
        expr, p = next(iter(tables.values()))
        result["one_explanation"] = {
            "expression": expr,
            "source": a,
            "target": [b[j] for j in p],
        }
        counts = [sum((k >> i) & 1 for k in tables) for i in range(1 << len(a))]
        best = max(
            range(len(counts)), key=lambda i: min(counts[i], len(tables) - counts[i])
        )
        if 0 < counts[best] < len(tables):
            result["next_example"] = {name: (best >> j) & 1 for j, name in enumerate(b)}
    return result

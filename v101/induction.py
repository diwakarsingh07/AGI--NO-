"""Active identification of integer sequence programs over a growing vocabulary."""
from collections import Counter
from itertools import product

from v100.representation import TRANSFORMS, REDUCE, run


def check(x):
    if not isinstance(x, (list, tuple)):
        raise ValueError("Expected a list of readings")
    x = tuple(x)
    run((), x)
    return x


def library(macros, depth):
    # A reused chain costs one expansion. Limit expanded length and total search work.
    macros = sorted(set(map(tuple, macros)), key=lambda a: (len(a), a))
    if len(macros) > 12 or any(not 2 <= len(m) <= 4 or
                               not all(k in TRANSFORMS for k in m) for m in macros):
        raise ValueError("Invalid learned vocabulary")
    units = macros + [(k,) for k in TRANSFORMS]
    seen = set()
    for n in range(depth + 1):
        for parts in product(units, repeat=n):
            prefix = sum(parts, ())
            if len(prefix) > 4 or prefix in seen:
                continue
            seen.add(prefix)
            yield prefix


def candidates(inputs, macros, depth):
    cache = {(): inputs}
    for prefix in library(macros, depth):
        # At least one reading must remain even on the shortest supported list.
        if prefix.count("diff") > 3:
            continue
        vals = inputs
        for j, op in enumerate(prefix):
            key = prefix[:j+1]
            if key not in cache:
                cache[key] = [TRANSFORMS[op](x) for x in vals]
            vals = cache[key]
        for name, reduce in REDUCE.items():
            yield prefix + (name,), tuple(reduce(x) for x in vals)


def identify(pool, observe, macros=(), budget=10, max_depth=2, exhaustive=False):
    """Query only selected rows unless the caller already supplied every label."""
    inputs = [check(x) for x in pool]
    if not 5 <= len(inputs) <= 128 or len(inputs) != len(set(inputs)):
        raise ValueError("Supply 5..128 distinct observations")
    if type(budget) != int or not 1 <= budget <= 128 or max_depth not in (1, 2):
        raise ValueError("Invalid search limits")
    # Synthetic challenges only distinguish hypotheses. They have no labels.
    import random
    rng = random.Random(418)
    probes = [tuple(rng.randint(-8, 8) for _ in range(n)) for n in range(4, 20)]
    probes += [(0, 1, 0, 1), (2, 5, 2, 5), (7, 7, 7, 7), (0, 2, 4, 6)]
    known = {}
    history = []

    def read(i):
        y = observe(inputs[i])
        if type(y) != int:
            raise ValueError("Only integer measurements are supported")
        known[i] = y

    if exhaustive:
        for i in range(len(inputs)):
            read(i)

    for depth in range(1, max_depth+1):
        options = {}
        for rule, sig in candidates(inputs + probes, macros, depth):
            if all(sig[i] == y for i, y in known.items()):
                options.setdefault(sig, rule)
        history.append({"depth": depth, "candidates": len(options)})
        challenges = 0
        while options:
            unused = [i for i in range(len(inputs)) if i not in known]
            if len(options) == 1 and (exhaustive or challenges >= 3):
                rule = next(iter(options.values()))
                return dict(status="learned", rule=list(rule), probes=list(known.items()),
                            depth=depth, history=history)
            if not unused or len(known) >= budget:
                break
            if len(options) > 1:
                def impurity(i):
                    return sum(n*n for n in Counter(s[i] for s in options).values())
                idx = min(unused, key=impurity)
                if impurity(idx) == len(options)**2:
                    break  # indistinguishable in this pool, different on novel inputs
            else:
                # Try to falsify even a unique shallow survivor using deeper rivals.
                rivals = set()
                if depth < max_depth:
                    for _, s in candidates(inputs, macros, depth+1):
                        if all(s[i] == y for i, y in known.items()):
                            rivals.add(s)
                current = next(iter(options))
                idx = max(unused, key=lambda i: (sum(s[i] != current[i] for s in rivals),
                                                len(set(inputs[i])) , -i))
                challenges += 1
            read(idx)
            options = {s: rule for s, rule in options.items() if s[idx] == known[idx]}
        if options:
            return dict(status="unknown", reason="ambiguous or insufficient checks",
                        probes=list(known.items()), history=history)
    return dict(status="unknown", reason="no consistent program",
                probes=list(known.items()), history=history)


def learn_all(tasks):
    """Relearn from the active sources only. Two distinct reductions support a macro."""
    results = {}
    used = {}
    macros = []
    for name, rows in tasks.items():
        if not isinstance(rows, list) or not 5 <= len(rows) <= 128:
            raise ValueError("Supply 5..128 labeled examples")
        if any(not isinstance(row, list) or len(row) != 2 for row in rows):
            raise ValueError("Expected [readings, label] pairs")
        labels = {check(x): y for x, y in rows}
        if len(labels) != len(rows):
            raise ValueError("Duplicate sequence")
        model = identify(list(labels), labels.__getitem__, macros, exhaustive=True)
        results[name] = model
        if model.get("rule"):
            prefix = tuple(model["rule"][:-1])
            used.setdefault(prefix, set()).add(model["rule"][-1])
            if len(prefix) >= 2 and len(used[prefix]) >= 2 and prefix not in macros and len(macros) < 12:
                macros.append(prefix)
    return results, macros

"""Two-ended integer program synthesis with an explicit vector-operation budget."""
import base64
import operator
import random
import zlib

OPS = {"+":operator.add, "-":operator.sub, "*":operator.mul, "//":operator.floordiv, "%":operator.mod}
ATOMS = [(op,n) for op in OPS for n in range(1 if op in ("+","-") else 2,9)]
FIT = (0,1,2,3,4,5,6,7,8,9,10,11,13,17,21,28,39,51,68)
CHECK = (12,14,16,19,23,32,43,54,69,80,99,127)


def apply(program, x):
    for op,k in program:
        x = OPS[op](x,k)
    return x


def inverse(row, op, n):
    if op == "*":
        if any(v%n for v in row):
            return None
        return tuple(v//n for v in row)
    return tuple(v-n if op=="+" else v+n for v in row)


def synthesize(fit, checks, budget=40000):
    """Share a two-operation forward bank, then invert injective suffixes only."""
    if not 1 <= len(fit) <= 64 or set(fit)!=set(checks) or not 1 <= budget <= 40000:
        raise ValueError("Supply 1..64 named tasks with independent checks")
    for name in fit:
        if (set(fit[name])!=set(FIT) or set(checks[name])!=set(CHECK)
                or any(type(y)!=int for y in [*fit[name].values(),*checks[name].values()])):
            raise ValueError("Use the specified fit and check positions")
    bank = {FIT:()}
    layer = [FIT]
    work = 0
    programs = {}
    for _ in range(2):
        nxt = []
        for x in layer:
            for op,n in ATOMS:
                if work >= budget:
                    return programs,work
                work += 1
                row = tuple(OPS[op](v,n) for v in x)
                if row not in bank:
                    bank[row] = bank[x]+((op,n),)
                    nxt.append(row)
        layer = nxt
    for name, targets in fit.items():
        output = tuple(targets[i] for i in FIT)
        stack = [(output,())]
        seen = {output}
        while stack:
            x,suffix = stack.pop(0)
            if x in bank:
                program = bank[x]+suffix
                if work+len(program)>budget:
                    return programs,work
                work += len(program)
                # Check once. Never select a different formula using check failures.
                if all(apply(program, i)==y for i,y in checks[name].items()):
                    programs[name] = program
                break
            if len(suffix)==2:
                continue
            for op,n in ATOMS:
                if op not in ("+","-","*"):
                    continue
                if work >= budget:
                    return programs,work
                work += 1
                prior = inverse(x, op, n)
                if prior is not None and prior not in seen:
                    seen.add(prior)
                    stack.append((prior,((op,n),)+suffix))
    return programs, work


def benchmark():
    # Same 22 targets as the V51 suite, including the unsupported compressor.
    tasks = {"b64_frame":lambda n:len(b"data:"+base64.b64encode(bytes(n))),
             "b32_frame":lambda n:len(b"row:"+base64.b32encode(bytes(n))),
             "unrelated":lambda n:3*n+2, "compressed":lambda n:len(zlib.compress(bytes(n)))}
    for width in (3,5,7):
        for price in (3,6):
            for fee in (1,4,7):
                tasks[f"bill_{width}_{price}_{fee}"] = (
                    lambda n,w=width,p=price,f=fee:sum(p for _ in range(0,n,w))+f)
    def data(xs):
        return {k:{x:fn(x) for x in xs} for k,fn in tasks.items()}
    programs,cost = synthesize(data(FIT),data(CHECK))
    test = random.Random(5101).sample(range(128,4097),64)
    correct = sum(apply(path,x)==tasks[k](x) for k,path in programs.items() for x in test)
    return dict(accepted=len(programs), targets=len(tasks), attempts=cost, budget=40000,
                correct=correct, wrong=64*len(programs)-correct, abstained=64*(len(tasks)-len(programs)),
                unsupported=sorted(set(tasks)-set(programs)), programs=programs)

"""Typed, bottom-up sequence representation search and active identification."""
from collections import Counter
from functools import lru_cache
from itertools import product

TRANSFORMS={
    "diff":lambda x: tuple(b-a for a,b in zip(x,x[1:])),
    "magnitude":lambda x: tuple(map(abs,x)),
    "change":lambda x: tuple(int(a!=0) for a in x),
    "rank":lambda x: tuple(sorted(set(x)).index(i) for i in x),
    "sort":lambda x: tuple(sorted(x)),
    "center":lambda x: tuple(i-x[0] for i in x),
    "prefix":lambda x: tuple(sum(x[:i+1]) for i in range(len(x))),
}
REDUCE={"sum":sum,"max":max,"min":min,"size":len,"end":lambda x:x[-1],
        "distinct":lambda x:len(set(x))}
OPS={**TRANSFORMS,**REDUCE}


def run(path,x):
    value=tuple(x)
    if not 4<=len(value)<=64 or any(type(k)!=int or abs(k)>1000000 for k in value):
        raise ValueError("Use 4..64 bounded integer readings")
    for op in path:
        value=OPS[op](value)
    return value


@lru_cache(maxsize=4)
def library(depth):
    if depth not in range(4):
        raise ValueError("Depth 0..3")
    return tuple(p+(r,) for d in range(depth+1) for p in product(TRANSFORMS,repeat=d) for r in REDUCE)


def train(pool,observe,budget=8,depth=2,imports=()):
    """Only query the oracle at the chosen point. Equivalence is relative to the pool."""
    if not pool or len(pool)>128 or not 0<=budget<=len(pool):
        raise ValueError("Invalid probe budget")
    options={}
    costs={}
    for path in library(depth):
        sig=tuple(run(path,x) for x in pool)
        cost=len(path)
        if sig not in costs or cost<costs[sig]:
            costs[sig]=cost
            options[sig]=path
    for macro in imports:
        if not 1<=len(macro)<=3 or any(op not in TRANSFORMS for op in macro):
            raise ValueError("Invalid representation")
        for r in REDUCE:
            path=tuple(macro)+(r,)
            sig=tuple(run(path,x) for x in pool)
            if costs.get(sig,99)>2:
                options[sig]=path
                costs[sig]=2
    history=[]
    for _ in range(budget):
        if len(options)<=1:
            break
        # Minimize the expected remaining set under uniform signature weights.
        def uncertainty(i):
            return sum(n*n for n in Counter(sig[i] for sig in options).values())
        idx=min(range(len(pool)),key=uncertainty)
        label=observe(pool[idx])
        history.append((idx,label))
        options={s:p for s,p in options.items() if s[idx]==label}
    # Challenge even a unique survivor on two unobserved inputs.
    if len(options)==1:
        checked={i for i,_ in history}
        sig=next(iter(options))
        challenges=0
        for i in reversed(range(len(pool))):
            if i in checked or len(history)>=budget or challenges==2:
                continue
            y=observe(pool[i])
            challenges+=1
            history.append((i,y))
            if sig[i]!=y:
                options.clear()
                break
        if challenges<2:
            options.clear()
    paths=sorted(options.values(),key=lambda p:(len(p),p))
    return {"rule":paths[0] if len(paths)==1 else None,"remaining":len(paths),"probes":history}


def reusable(programs):
    counts=Counter(tuple(p[:-1]) for p in programs if p and len(p)>2)
    return [p for p,n in counts.items() if n>=2]


def evaluate(seed=101):
    import random
    rng=random.Random(seed)
    pool=[tuple(rng.randint(-5,5) for _ in range(8)) for _ in range(60)]
    pool+=[(2,)*8,(0,1)*4,tuple(range(8)),(0,0,0,5,5,5,7,7)]
    def movement(x):
        return [abs(x[i]-x[i-1]) for i in range(1,len(x))]
    teachers=[lambda x:sum(movement(x)),lambda x:max(movement(x))]
    sources=[train(pool,f) for f in teachers]
    macros=reusable([s["rule"] for s in sources])
    # Sensor levels -> changes in daily demand. New reduction, longer, larger inputs.
    target=lambda x:len(set(movement(x)))
    cold=train(pool,target,depth=1)
    warm=train(pool,target,depth=1,imports=macros)
    deep=train(pool,target,depth=2)
    tests=[tuple(rng.randrange(101) for _ in range(18)) for _ in range(100)]
    tests+=[(8,)*18,(3,7)*9]
    for row in [cold,warm,deep]:
        row["correct"]=sum(run(row["rule"],x)==target(x) for x in tests) if row["rule"] else 0
        row["abstained"]=0 if row["rule"] else len(tests)
    return dict(sources=sources,representations=macros,cold=cold,transfer=warm,deep=deep,total=len(tests))

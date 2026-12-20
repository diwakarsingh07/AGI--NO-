"""Isolated synthetic teacher. No training examples or labels are imported by inference."""
from dataclasses import dataclass
import random

@dataclass
class Problem:
    text: str
    answer: str
    # These annotations are only used for intermediate supervision during training.
    clauses: list
    query: tuple
    depth: int

# Templates describe one strict relation. Paired questions share every premise.
STYLES = {
    "order": (["X before Y","Y after X","X is before Y","Y is after X"],
              ["Is X before Y","Is Y after X"]),
    "race": (["X outranks Y","Y trails X","X ranks above Y","Y ranks below X"],
             ["Does X outrank Y","Does Y trail X"]),
    "time": (["X precedes Y","Y follows X","X comes before Y","Y comes after X"],
             ["Does X precede Y","Does Y follow X"]),
    "paraphrase": (["X is earlier than Y","Y is later than X","X came before Y","Y came after X"],
                   ["Is X earlier than Y","Is Y later than X"]),
    "height": (["X is taller than Y","Y is shorter than X"],
               ["Is X taller than Y","Is Y shorter than X"]),
    "mass": (["X is heavier than Y","Y is lighter than X"],
             ["Is X heavier than Y","Is Y lighter than X"]),
    "value": (["X exceeds Y","Y is less than X","X is greater than Y"],
              ["Does X exceed Y","Is X greater than Y","Is Y less than X"]),
    "dependency": (["Y depends on X","Y requires X","X is needed by Y"],
                   ["Does Y depend on X","Does Y require X","Is X needed by Y"]),
    "recombine": (["X comes before Y","Y is after X","X precedes Y","Y follows X"],
                  ["Does X come before Y","Does Y come after X"]),
    "blind": (["X predates Y","Y succeeds X"],["Does X predate Y","Does Y succeed X"]),
}
LABELS = {(1,0):"YES",(0,1):"NO",(0,0):"unknown",(1,1):"conflict"}


def generate(seed,n,split,depth,style="order",case="connected",interior=False):
    rng=random.Random(seed)
    facts,questions=STYLES[style]
    rows=[]
    for i in range(n):
        names=[f"{split}{i}z{k}" for k in range(depth+9)]
        rng.shuffle(names)
        chain=names[:depth+1]
        a,b=chain[0],chain[-1]
        other=names[depth+1:]
        arcs=list(zip(chain,chain[1:]))
        if interior:
            arcs+=[(other[0],a),(b,other[1])]
        if case=="unknown":
            arcs.pop(rng.randrange(depth))
        elif case=="conflict":
            arcs.append((b,a))
        elif case=="branch":
            arcs.extend([(chain[0],other[4]),(other[4],other[5]),(other[5],b)])
        elif case!="connected":
            raise ValueError(case)
        arcs.append((other[2],other[3]))
        rng.shuffle(arcs)
        def render(template,x,y):
            return template.replace("X",x).replace("Y",y)
        parts=[(render(rng.choice(facts),x,y),x,y) for x,y in arcs]
        body="".join(s+". " for s,_,_ in parts)
        template=rng.choice(questions)
        for x,y,ans in [(a,b,"YES"),(b,a,"NO")]:
            label={"unknown":"unknown","conflict":"conflict"}.get(case,ans)
            q=render(template,x,y)
            rows.append(Problem(body+q+"?",label,parts+[(q,x,y)],(x,y),depth))
    return rows


def training(seed,count):
    out=[]
    rng=random.Random(seed)
    for i in range(count):
        out.extend(generate(rng.randrange(10**8),1,f"T{seed}x{i}",rng.randint(1,4),
                            rng.choice(["order","time","race","paraphrase","height","mass","value","dependency"]),
                            rng.choice(["connected","unknown","conflict","connected"]),
                            bool(i%2)))
    return out

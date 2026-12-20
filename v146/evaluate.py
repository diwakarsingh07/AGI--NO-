"""Measure raw neural generation, controls, and a matched comparison to the V145 decoder."""
from pathlib import Path
from collections import Counter
import json
import random
import re
import time
import torch

from neural.dynamic import load
from v102.adapt import generate_batch
from .model import batch,load_model
from .data import generate, LABELS


def oracle(row):
    # Independent transitive closure for checking generated benchmark labels only.
    edges={(a,b) for _,a,b in row.clauses[:-1]}
    names={n for e in edges for n in e}
    for v in sorted(names):
        edges.update({(a,b) for a in names for b in names if (a,v) in edges and (v,b) in edges})
    a,b=row.query
    return LABELS[(int((a,b) in edges),int((b,a) in edges))]


def tests(n=24):
    out={}
    configs=[
        ("plain",2,"order","connected"),("interior",4,"order","connected"),
        ("length9",9,"order","connected"),("length20",20,"order","connected"),
        ("reverse_wording",7,"paraphrase","connected"),("ranking",6,"race","connected"),
        ("mass",8,"mass","connected"),("height",8,"height","connected"),
        ("value",9,"value","connected"),("dependency",8,"dependency","connected"),
        ("recombined",8,"recombine","connected"),("branch",7,"time","branch"),
        ("disconnected",7,"order","unknown"),("cycle",6,"order","conflict"),
        ("unseen_verbs",6,"blind","connected")]
    for i,(key,depth,style,case) in enumerate(configs):
        rows=generate(73501+i,n,f"Probe{i}w",depth,style,case,i!=0)
        assert all(oracle(r)==r.answer for r in rows)
        out[key]=[(r.text,r.answer) for r in rows]
    names="Mira Kai Dev Ria Ravi Noor Leela Sid Farah Pia Vik Sam Raj Neha".split()
    rng=random.Random(988)
    human=[]
    for j in range(n):
        a,b,c,d=rng.sample(names,4)
        links=[f"{b} before {c}.",f"{a} before {b}.",f"{c} before {d}."]
        rng.shuffle(links)
        for x,y,label in [(a,d,"YES"),(d,a,"NO")]:
            human.append((" ".join(links)+f" Is {x} before {y}?",label))
    out["real_names"]=human
    out["front_question"]=[(q.rsplit(". ",1)[1]+" "+q.rsplit(". ",1)[0]+".",a)
                           for q,a in out['interior']]
    # Reverse the entire story while keeping the question fixed.
    swap=[]
    for _ in range(n):
        a,b,c,d=rng.sample(names,4)
        for u,v,w,x,y in [(a,b,c,d,"YES"),(d,c,b,a,"NO")]:
            swap.append((f"{v} before {w}. {u} before {v}. {w} before {x}. Is {a} before {d}?",y))
    out["reverse_story"]=swap
    return out


def summary(rows,outputs,allowed=None):
    assert len(rows)==len(outputs) and len(rows)%2==0
    right=[p==y for p,(_,y) in zip(outputs,rows)]
    valid=set(LABELS.values()) if allowed is None else set(allowed)
    if any(y not in valid for _,y in rows):raise ValueError("Reference outside task labels")
    invalid=sum(p not in valid for p in outputs)
    return dict(total=len(rows),correct=sum(right),wrong=len(rows)-sum(right)-invalid,invalid=invalid,
                both=sum(a and b for a,b in zip(right[::2],right[1::2])),pairs=len(rows)//2,
                distribution=dict(Counter(outputs)),errors=[dict(prompt=q,expected=y,generated=p)
                    for (q,y),p in zip(rows,outputs) if p!=y][:1])


@torch.inference_mode()
def assess(initial,folder,device="cpu",n=24):
    root=Path(folder)
    model,tok=load_model(root/'model.pt',device)
    suite=tests(n)
    findings={}
    def run(rows,**options):
        ys=[]
        for i in range(0,len(rows),16):
            ys+=model.generate([q for q,_ in rows[i:i+16]],tok,limit=4,**options)
        return summary(rows,ys)
    for name,rows in suite.items():
        findings[name]=run(rows)
        print(name,findings[name]['correct'],'/',len(rows),flush=True)
    probe=suite['length9']+suite['disconnected']+suite['cycle']
    ablations=dict(normal=run(probe),no_recurrence=run(probe,rounds=0),
                   one_round=run(probe,rounds=1),no_prefix_content=run(probe,disable=True))
    readout=[]
    for i in range(0,len(probe),16):
        xs=batch([q for q,_ in probe[i:i+16]],model.vocab,device)
        for row in model.reader(*xs).tolist():
            readout.append(LABELS[int(row[2]>.5),int(row[1]>.5)])
    ablations["reader_threshold_control"]=summary(probe,readout)
    base,t0=load(initial)
    base.to(device)
    comparison={}
    for name in ('real_names','reverse_story'):
        rows=suite[name]
        prompts=[q for q,y in rows]
        comparison[name]=dict(v145=summary(rows,generate_batch(base,t0,prompts,96,4)),
                              v146_without_reader=summary(rows,generate_batch(model.net,tok,prompts,96,4)),
                              v146=findings[name])
    report=dict(tests=findings,ablations=ablations,matched=comparison,
                environment=dict(device=device,torch=str(torch.__version__)))
    (root/'evaluation.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    import sys
    assess(*sys.argv[1:3])

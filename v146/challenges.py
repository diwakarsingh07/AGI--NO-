"""Independent controls with random networks, measured file sizes and distractors."""
from pathlib import Path
import json
import random
import statistics
import sysconfig
import time
import torch
from .model import load_model
from .runtime import load,compact,supported
from .evaluate import summary
from .data import LABELS
from neural.dynamic import load as load_base
from v102.adapt import generate_batch


def networks():
    rng=random.Random(42715)
    out=[]
    for trial in range(80):
        n=rng.randint(7,15)
        names=[f"K{trial}_{v}" for v in range(n)]
        edges=rng.sample([(i,j) for i in range(n) for j in range(n) if i!=j],
                         rng.randrange(n//2,2*n+1))
        # Generate the reference relation with a matrix power, never available to the model.
        import numpy as np
        a=np.eye(n)
        for i,j in edges:a[i,j]=1
        reachable=np.linalg.matrix_power(a,n)>0
        desc=[rng.choice([f"{names[j]} requires {names[i]}.",f"{names[i]} is needed by {names[j]}."])
              for i,j in edges]
        x,y=rng.sample(range(n),2)
        for i,j in [(x,y),(y,x)]:
            out.append((" ".join(desc)+f" Does {names[j]} depend on {names[i]}?",
                        LABELS[bool(reachable[i,j]),bool(reachable[j,i])]))
    return out


def sizes():
    root=Path(sysconfig.get_path("stdlib"))
    entries={f.stat().st_size:f.stem for f in sorted(root.glob("*.py")) if f.is_file() and not f.is_symlink()}
    rng=random.Random(8135)
    pool=sorted(entries)
    rows=[]
    for i in range(32):
        sizes=sorted(rng.sample(pool,13),reverse=True)
        # Real file lengths determine comparisons. Only relational sentences reach the network.
        names=["file_"+entries[z] for z in sizes]
        desc=[rng.choice([f"{x} exceeds {y}.",f"{y} is less than {x}."]) for x,y in zip(names,names[1:])]
        rng.shuffle(desc)
        x,y=rng.sample(range(1,len(names)-1),2)
        for a,b in [(x,y),(y,x)]:
            rows.append((" ".join(desc)+f" Is {names[a]} greater than {names[b]}?",
                         "YES" if sizes[a]>sizes[b] else "NO"))
    return rows


def check(folder,initial,device='cpu'):
    root=Path(folder)
    model,tok=load_model(root/'model.pt',device)
    r,v,g=load(root/'adapted.pt',device)
    out={}
    for name,rows in [('arbitrary_dependencies',networks()),('relative_sizes',sizes())]:
        texts=[q for q,_ in rows]
        big,small=[],[]
        for i in range(0,len(rows),8):
            inputs=texts[i:i+8]
            big+=model.generate(inputs,tok,4)
            small+=compact(r,v,inputs)
        out[name]=dict(full=summary(rows,big),compact=summary(rows,small),
                       allowed=sum(supported(q,v,g) for q in texts))
    baseline,t0=load_base(initial)
    baseline.to(device)
    binding=[]
    for u,w in [('red','green'),('white','black'),('blue','gold'),('pink','orange')]:
        for a,b in [(u,w),(w,u)]:
            for name,answer in [('A',a),('B',b)]:
                binding.append((f"A has {a}. B has {b}. What does {name} have?",answer))
    for label,m,t in [('v145_memory',baseline,t0),('v146_backbone_memory',model.net,tok)]:
        out[label]=summary(binding,generate_batch(m,t,[q for q,y in binding],96,4),allowed={a for _,a in binding})
    if device=='cpu':
        latency={}
        for key,prompt in [('short','Ada before Vik. Vik before Sun. Is Ada before Sun?'),
                           ('long',sizes()[0][0])]:
            for name,fn in [('compact',lambda:compact(r,v,[prompt])),
                            ('full',lambda:model.generate([prompt],tok,limit=4))]:
                fn()
                times=[]
                for _ in range(9):
                    t=time.perf_counter()
                    fn()
                    times.append(1000*(time.perf_counter()-t))
                latency[key+'_'+name]=round(statistics.median(times),3)
        out["cpu_median_ms"]=latency
        out["threads"]=torch.get_num_threads()
    (root/"challenges.json").write_text(json.dumps(out,indent=2))
    return out

if __name__=='__main__':
    import sys
    check(*sys.argv[1:3])

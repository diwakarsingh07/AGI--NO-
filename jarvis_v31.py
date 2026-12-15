"""JARVIS V31. Python routes wires, a shared NumPy MLP executes each gate.
Run python jarvis_v31.py to train and test. Use --ask "..." with the saved npz.
"""
import argparse
import json
import random
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def table(n):
    return tuple(n >> i & 1 for i in range(4))


def reference(gates, inputs, forced, goal, samples=None):
    state = inputs.copy()
    for name, a, b, t in gates:
        if name in forced:
            state[name] = forced[name]
            continue
        key = t + (state[a], state[b])
        state[name] = t[state[a] + 2 * state[b]]
        if samples is not None:
            samples[key] = state[name]
    return state[goal]


def fit(samples):
    # Each distinct local case receives equal weight.
    x = np.array(list(samples), dtype=float) * 2 - 1
    y = np.array(list(samples.values()), dtype=float)[:, None]
    rng = np.random.default_rng(307)
    params = [rng.normal(0,.4,(6,32)), np.zeros(32),
              rng.normal(0,.2,(32,1)), np.zeros(1)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    w,b,u,c = params
    for step in range(1,501):
        h = np.tanh(x @ w + b)
        logits = h @ u + c
        if step in (1,100,250,500):
            print("step", step, "training accuracy", ((logits>0)==y).mean(), flush=True)
        dz = (1/(1+np.exp(-logits))-y)/len(x)
        dh = (dz @ u.T)*(1-h*h)
        grads = [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]
        for p,g,mm,vv in zip(params,grads,m,v):
            mm *= .9
            mm += .1*g
            vv *= .999
            vv += .001*g*g
            p -= .025*(mm/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1e-8)
    return params


def solve(text, weights):
    """Parse ordered V30 syntax and execute using only learned local predictions."""
    if len(text)>32768:
        raise ValueError("Circuit too long")
    parts = text.strip().split(";")
    if not 2 <= len(parts) <= 257:
        raise ValueError("Expected 1..256 gates")
    gates = []
    outputs = set()
    for part in parts[:-1]:
        match = re.fullmatch(r"\s*(\w+)\((\w+),(\w+)\)\s*=\s*([01](?:\s*[01]){3})\s*",part)
        if not match or match[1] in outputs:
            raise ValueError("Malformed or repeated gate")
        outputs.add(match[1])
        gates.append((*match.groups()[:3],tuple(int(ch) for ch in match[4] if ch in "01")))
    words = parts[-1].split()
    if not words or not words[-1].endswith("?") or words[-1][:-1] not in outputs:
        raise ValueError("Expected a gate query")
    goal = words.pop()[:-1]
    forced = {}
    state = {}
    if len(words)>=2 and words[-2]=="force":
        f = re.fullmatch(r"(\w+)=([01])",words[-1])
        if not f or f[1] not in outputs:
            raise ValueError("Invalid intervention")
        forced[f[1]]=int(f[2])
        words=words[:-2]
    for word in words:
        m=re.fullmatch(r"(\w+)=([01])",word)
        if not m or m[1] in state or m[1] in outputs:
            raise ValueError("Invalid input")
        state[m[1]]=int(m[2])
    w,b,u,c=weights
    for name,left,right,t in gates:
        if left not in state or right not in state:
            raise ValueError("Missing or forward reference")
        if name in forced:
            state[name]=forced[name]
        else:
            x=np.asarray(t+(state[left],state[right]),dtype=float)*2-1
            state[name]=int((np.tanh(x@w+b)@u+c).item()>0)
    return state[goal]


def cases(groups,rng,long=False):
    for a,b in groups:
        nums=[a,b]+([rng.randrange(8)] if long else [])
        for j in range(1<<(len(nums)+1)):
            inputs={k:j>>i&1 for i,k in enumerate("ABCD"[:len(nums)+1])}
            for forced in ({},{"U":0},{"U":1}):
                yield nums,inputs,forced


def chain(nums,inputs,flip=0,names=None):
    names=names or list("UVW")
    keys=list(inputs)
    return [(names[i],names[i-1] if i else keys[0],keys[i+1],
             table(n ^ (flip if i==len(nums)-1 else 0))) for i,n in enumerate(nums)]


def stress(depth):
    rng=random.Random(3100+depth)
    for _ in range(256):
        # Every gate preserves or negates the incoming bit for each fixed right input.
        nums=rng.choices([5,6,9,10],k=depth)
        inputs={f"x{i}":rng.randrange(2) for i in range(depth+1)}
        yield nums,inputs,{}


def evaluate(rows,weights,rename=False):
    rng=random.Random(772)
    right=both=yes=total=0
    for nums,inputs,forced in rows:
        names=rng.sample([f"node{i}" for i in range(100)],len(nums)) if rename else None
        wins=0
        for flip in (0,15):
            gates=chain(nums,inputs,flip,names)
            goal=gates[-1][0]
            prompt=" ".join(f"{k}({a},{b})="+" ".join(map(str,t))+";" for k,a,b,t in gates)
            order=list(inputs.items())
            if rename:
                rng.shuffle(order)
            prompt+=" "+" ".join(f"{k}={v}" for k,v in order)
            if forced:
                prompt+=f" force U={forced['U']}"
            guess=solve(prompt+f" {goal}?",weights)
            gold=reference(gates,inputs,forced,goal)
            wins+=int(guess==gold)
            yes+=guess
            total+=1
        right+=wins
        both+=int(wins==2)
    return dict(correct=right,total=total,both=both,pairs=total//2,yes=yes)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[f"arr_{i}"] for i in range(4)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ask")
    parser.add_argument("--weights",default="v31.npz")
    args=parser.parse_args()
    if args.ask:
        print("YES" if solve(args.ask,load(args.weights)) else "NO")
        return
    rng=random.Random(307)
    groups=[(a,b) for a in range(16) for b in range(8)]
    rng.shuffle(groups)
    samples={}
    for nums,x,z in cases(groups[:100],rng):
        for flip in (0,15):
            reference(chain(nums,x,flip),x,z,"V",samples)
    print("Distinct gate cases from V30 training circuits",len(samples))
    root=Path(tempfile.mkdtemp(prefix="v31-"))
    path=root/"v31.npz"
    np.savez(path,*fit(samples))
    weights=load(path)
    results={"parameters":sum(p.size for p in weights),"local_cases":len(samples)}
    for depth in (2,3,5,10,20):
        rows=cases(groups[112:],rng,depth==3) if depth<=3 else stress(depth)
        results[str(depth)]=evaluate(rows,weights,depth>3)
        print(depth,"gates",results[str(depth)],flush=True)
    report=root/"metrics.json"
    report.write_text(json.dumps(results,indent=2))
    bundle=root/"JARVIS_V31.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        for file in (path,report,Path(__file__)):
            z.write(file,file.name)
    print(bundle)
    try:
        from google.colab import files
    except ImportError:
        return
    files.download(str(bundle))


if __name__=="__main__":
    main()

"""Linux single-writer graph snapshots. The journal is authoritative."""
import ctypes
import json
import os
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np


def compile_graph(root):
    so = root / "graph.so"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        binary = Path(tmp) / "graph.so"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O3",
                        "-fPIC", "-shared", str(Path(__file__).with_name("propagate.c")),
                        "-o", str(binary)], check=True)
        binary.replace(so)


class CSR:
    def __init__(self, root):
        self.lib = ctypes.CDLL(str((root / "graph.so").resolve()))
        self.fn = self.lib.propagate
        u = ctypes.c_uint32
        ptr = np.ctypeslib.ndpointer(dtype=np.uint32, ndim=1, flags=("ALIGNED","C_CONTIGUOUS"))
        self.fn.argtypes = [u,u,u,ptr,ptr,ptr,ptr,ptr,u,ptr]
        self.fn.restype = ctypes.c_int
        self.arr = [np.load(root / (k+".npy"), mmap_mode="r", allow_pickle=False)
                    for k in ("offset","incident","head","arity")]
        offset, incident, head, arity = self.arr
        self.n = len(offset)-1
        if (len(arity)!=len(head) or not 0<self.n<2**32 or
            max(len(head),len(incident))>=2**32-1):
            raise ValueError("Invalid CSR lengths")

    def run(self, seeds):
        if len(seeds)>=2**32 or any(type(v)!=int or not 0<=v<self.n for v in seeds):
            raise ValueError("Unknown seed")
        given = np.asarray(seeds,dtype=np.uint32)
        trace = np.zeros(self.n,dtype=np.uint32)
        code = self.fn(self.n,len(self.arr[2]),len(self.arr[1]),*self.arr,given,len(given),trace)
        if code:
            raise ValueError(f"CSR traversal failed ({code})")
        return trace


def store(root, arrays):
    for k,v in zip(("offset","incident","head","arity"),arrays,strict=True):
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as file:
            np.save(file,np.asarray(v,dtype=np.uint32),allow_pickle=False)
        Path(file.name).replace(root/(k+".npy"))


class Memory:
    def __init__(self,root):
        self.root = Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.path = self.root/"journal.jsonl"
        self.events = [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []
        if not (self.root/"graph.so").exists():
            compile_graph(self.root)
        self.cache = None

    def append(self,event):
        event["time"] = datetime.now(timezone.utc).isoformat()
        with self.path.open("a") as f:
            f.write(json.dumps(event,allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
        self.events.append(event)
        self.cache = None

    def teach(self,premises,head,source):
        if not isinstance(premises,list) or not premises or not all(
            isinstance(k,str) and k.strip() and len(k)<=256 for k in [*premises,head,source]):
            raise ValueError("Supply premise labels, conclusion and provenance")
        labels=sorted(set(premises))
        for i,event in enumerate(self.events,1):
            if (event.get("needs"),event.get("head"),event.get("source"))==(labels,head,source):
                return i
        self.append(dict(op="rule",needs=sorted(set(premises)),head=head,source=source))
        return len(self.events)

    def review(self,rule,passed,evidence):
        if type(rule)!=int or not 1<=rule<=len(self.events) or self.events[rule-1]["op"]!="rule":
            raise ValueError("Unknown rule")
        if type(passed)!=bool or not isinstance(evidence,str) or not evidence.strip():
            raise ValueError("Supply a checked verdict with evidence")
        if any(e.get("rule")==rule and e.get("evidence")==evidence for e in self.events):
            raise ValueError("Evidence already used")
        self.append(dict(op="review",rule=rule,passed=passed,evidence=evidence))

    def snapshot(self,revision=None):
        rev = len(self.events) if revision is None else revision
        if type(rev)!=int or not 0<=rev<=len(self.events):
            raise ValueError("Unknown revision")
        if self.cache and self.cache[0]==rev:
            return self.cache[1:]
        rules={}
        for i,e in enumerate(self.events[:rev],1):
            if e["op"]=="rule":
                rules[i]={**e,"id":i,"active":True,"confidence":0.5}
            else:
                r=rules[e["rule"]]
                r["active"]=e["passed"]
                r["confidence"]+=0.25*(int(e["passed"])-r["confidence"])
        active=sorted((r for r in rules.values() if r["active"]),key=lambda r:-r["confidence"])
        distinct={}
        for rule in active:
            distinct.setdefault((tuple(rule["needs"]),rule["head"],rule["source"]),rule)
        active=list(distinct.values())
        labels=sorted({x for r in active for x in [*r["needs"],r["head"]]})
        ids={k:i for i,k in enumerate(labels)}
        edges=sorted((ids[p],i) for i,r in enumerate(active) for p in r["needs"])
        offset=np.zeros(max(1,len(ids))+1,dtype=np.uint32)
        for src,_ in edges:
            offset[src+1]+=1
        np.cumsum(offset,out=offset)
        store(self.root,(offset,[i for _,i in edges],[ids[r["head"]] for r in active],
                         [len(r["needs"]) for r in active]))
        self.cache=(rev,ids,active,CSR(self.root))
        return self.cache[1:]

    def infer(self,givens,goal,revision=None):
        if not isinstance(givens,list) or not all(isinstance(k,str) for k in [*givens,goal]):
            raise ValueError("Supply a list of labels and a goal")
        ids,rules,graph=self.snapshot(revision)
        trace=graph.run([ids[k] for k in set(givens) if k in ids])
        seen=set()
        proof=[]
        stack=[(goal,False)]
        while stack:
            label,done=stack.pop()
            if not done and label in seen:
                continue
            seen.add(label)
            v=int(trace[ids[label]]) if label in ids else 0
            if not v:
                return {"status":"given" if label in givens else "unknown","proof":[]}
            if v==2**32-1:
                continue
            r=rules[v-1]
            if done:
                proof.append(r)
            else:
                stack.append((label,True))
                stack.extend((k,False) for k in r["needs"])
        return {"status":"derived" if proof else "given","proof":proof}

    def search(self,text,limit=5):
        """Sparse TF-IDF over active labels and evidence. Recall only, never a proof."""
        import math
        import re
        from collections import Counter
        def tokens(s):
            return Counter(re.findall(r"[^\W_]+",s.casefold()))
        rules=self.snapshot()[1]
        docs=[tokens(" ".join([*r["needs"],r["head"],r["source"]])) for r in rules]
        freq=Counter(k for d in docs for k in d)
        def vector(d):
            weights={k:v*(1+math.log((len(docs)+1)/(freq[k]+1))) for k,v in d.items()}
            norm=math.sqrt(sum(x*x for x in weights.values())) or 1
            return {k:v/norm for k,v in weights.items()}
        query=vector(tokens(text))
        hits=[]
        for r,d in zip(rules,docs):
            score=sum(v*query.get(k,0) for k,v in vector(d).items())
            if score:
                hits.append({"rule":r,"score":score})
        return sorted(hits,key=lambda row:-row["score"])[:limit]

    def audit(self):
        # Preserve the journal and remove duplicate rules only in the compact snapshot.
        ids,rules,_=self.snapshot()
        return {"revision":len(self.events),"nodes":len(ids),"rules":len(rules),
                "unresolved":[r["id"] for r in rules if r["confidence"]==.5]}

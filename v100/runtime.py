"""JARVIS V100 offline runner for Linux. The data directory is local and single-writer."""
import argparse
import ast
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from . import causal, perception, representation
from .memory import Memory

HERE=Path(__file__).resolve().parent


def extract_legacy():
    """Read the existing source literals, without executing notebook cells."""
    cells=json.loads((HERE.parent/"JARVIS_V51.ipynb").read_text())["cells"]
    for cell,i,key,filename in [(2,0,"source","jarvis50.py"),(2,1,"lang","language33.py"),
                                (14,0,"lab_source","v51_lab.py")]:
        node=ast.parse("".join(cells[cell]["source"])).body[i]
        if not isinstance(node,ast.Assign) or node.targets[0].id!=key:
            raise ValueError("Unexpected V51 source layout")
        content=ast.literal_eval(node.value)
        compile(content,filename,"exec")
        yield filename,content


def hardware():
    available=None
    path=Path("/proc/meminfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available=int(line.split()[1])//1024
    return dict(cpus=os.cpu_count(),available_mib=available,
                width_limit=12 if available is None or available<2048 else 24)


def legacy(root):
    for name,source in extract_legacy():
        (root/name).write_text(source)
    sys.path.insert(0,str(root))
    import jarvis50 as j
    import v51_lab as programs
    db=j.setup50(root)
    weights,history,groups=j.train34()
    np.savez(root/"v34.npz",*weights)
    _,goal_training=j.train_goals(root)
    result={"training":history,"goals":goal_training,"circuits":{}}
    for depth in (2,3,5,10,20,50):
        examples=j.cases(groups[112:],j.random.Random(307),depth==3) if depth<=3 else j.stress(depth)
        result["circuits"][depth]=j.evaluate(examples,weights,depth>3)
    result["file_rules"]=[j.discover50(db,kind) for kind in ("plain","compressed")]
    result["storage_plan"]=j.budget_plan(db,"plain",2048,11,4)
    db.close()
    result["concepts"]=programs.experiment(root)
    db=programs.sqlite3.connect(root/"concepts.db")
    result["recovered"]=programs.recover(db)
    db.close()
    return result


def run(root,seed=93206):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a new output directory. Existing runs are preserved.")
    root.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    print("1/5 Rebuilding V51 baselines",flush=True)
    report={"seed":seed,"hardware":hardware(),"legacy":legacy(root)}
    print("2/5 Selecting sequence representations",flush=True)
    rep=report["representation"]=representation.evaluate(seed)
    print("3/5 Checking structural equations and planning",flush=True)
    report["causal"]=causal.evaluate(seed+1)
    print("4/5 Training, pruning and validating neural candidates",flush=True)
    report["perception"]=perception.evaluate(root,test_seed=seed+2,limit=report["hardware"]["width_limit"])
    print("5/5 Linking evidence and checking graph revision",flush=True)
    mem=Memory(root)
    mem.teach(["signal:rising","source:series"],"trend:up","demo rule 1")
    mem.teach(["trend:up"],"review:trend","demo rule 2")
    rule=mem.teach(["sample:bad"],"sample:accepted","deliberate falsification test")
    rev=len(mem.events)
    mem.review(rule,False,"counterexample-001")
    report["revision"]=[mem.infer(["sample:bad"],"sample:accepted",r)["status"]
                        for r in (rev,None)]
    if report["revision"]!=["derived","unknown"]:raise RuntimeError("Retraction failed")
    for label in perception.CLASSES:
        mem.teach([f"signal:{label}"],"signal:classified","shape taxonomy")
    report["integration"]=observe(root,np.arange(8),"series","review:trend")
    if report["integration"]["conclusion"]["status"]!="derived":
        print("Ambiguous calibration signal. No automatic action taken.")
    report["audit"]=mem.audit()
    report["elapsed_seconds"]=round(time.monotonic()-start,3)
    (root/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Report",root/"report.json",flush=True)
    return report


def observe(root,values,kind,goal):
    pred=perception.classify(root,values,kind)
    givens=["signal:"+pred["label"],"source:"+kind]
    return {"observation":pred,"conclusion":Memory(root).infer(givens,goal)}


def export_memory(path):
    """Copy baseline tables to a new database without carrying audit rows or free pages."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src, \
         closing(sqlite3.connect(":memory:")) as dst:
        src.execute("BEGIN")
        for name in ("edges", "world_log", "laws", "measurements", "hypotheses", "audit"):
            schema = src.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()[0]
            dst.execute(schema)
            if name != "audit":
                rows = src.execute(f"SELECT * FROM {name}")
                columns = ",".join("?" for _ in rows.description)
                dst.executemany(f"INSERT INTO {name} VALUES ({columns})", rows)
        dst.commit()
        return dst.serialize()


def archive(root,target):
    with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(HERE.iterdir()):
            if path.suffix in (".py",".c",".md",".jsonl") or path.name=="reference.json":
                z.write(path,"v100/"+path.name)
        for name in ("jarvis50.py","language33.py","v51_lab.py","v34.npz","goals.npz",
                     "concepts.db","signal.npz","report.json","journal.jsonl"):
            z.write(root/name,"run/"+name)
        z.writestr("run/memory.db",export_memory(root/"memory.db"))
        z.write(HERE.parent/"JARVIS_V51.ipynb","JARVIS_V51.ipynb")
        z.write(HERE.parent/"LICENSE","LICENSE")
        z.write(HERE.parent/"test_v100.py","test_v100.py")


def request(root,req):
    if not isinstance(req,dict) or not isinstance(req.get("op"),str):
        raise ValueError("Expected an operation")
    op=req["op"]
    if op=="hardware":return hardware()
    if op=="search":return Memory(root).search(req["text"])
    if op=="audit":return Memory(root).audit()
    if op=="discover":
        rows=req["pool"]
        ys=req["outputs"]
        if len(rows)!=len(ys) or not all(type(y)==int for y in ys):
            raise ValueError("Need an integer observation per row")
        labels={tuple(r):y for r,y in zip(rows,ys)}
        if len(labels)!=len(rows):raise ValueError("Duplicate input")
        bank=json.loads((root/"report.json").read_text())["representation"]["representations"]
        result=representation.train(list(labels),labels.__getitem__,min(len(rows),req.get("budget",8)),
                                    depth=req.get("depth",2),imports=bank if req.get("transfer",True) else ())
        if result["rule"]:result["prediction"]=representation.run(result["rule"],req["query"])
        return result
    if op=="plan":
        return causal.thermal_plan(req["start"],req["target"],
            lambda t,p:round(2*(.875*t+1.25+1.5*p))/2,req.get("horizon",24))
    if op=="effect":
        if len(req["A"])>32 or any(len(row)!=len(req["A"]) for row in req["A"]):
            raise ValueError("Use a square matrix of size 1..32")
        return causal.counterfactual(np.asarray(req["A"],float),np.array(req["factual"],float),
                                     {int(k):v for k,v in req["force"].items()}).tolist()
    if op=="series" or op=="image" or op=="audio":
        values=perception.read_wav(req["file"]) if op=="audio" else req["values"]
        return observe(root,values,op,req.get("goal","signal:classified"))
    if op=="voice":
        x=perception.voice_vector(req["file"])
        choices=[]
        for label,example in req["templates"].items():
            choices.append((float(x@perception.voice_vector(example)),label))
        choices.sort(reverse=True)
        if len(choices)<2:raise ValueError("Need at least two reference clips")
        score,label=choices[0]
        return {"label":label if score>.8 and score-choices[1][0]>.05 else "unknown","scores":choices}
    if op in ("teach","review","infer"):
        mem=Memory(root)
        if op=="teach":
            return {"id":mem.teach(req["needs"],req["head"],req["source"])}
        if op=="review":
            mem.review(req["rule"],req["passed"],req["evidence"])
            return {"revision":len(mem.events)}
        return mem.infer(req["given"],req["goal"],req.get("revision"))
    if op=="ask":
        sys.path.insert(0,str(root))
        import jarvis50 as j
        db=j.setup50(root)
        try:
            with np.load(root/"goals.npz",allow_pickle=False) as a:
                goals=a["arr_0"],a["arr_1"]
            return j.ask50(req["text"],db,j.load(root/"v34.npz"),goals)
        finally:db.close()
    if op=="mapping":
        import sqlite3
        sys.path.insert(0,str(root))
        import v51_lab
        db=sqlite3.connect(root/"concepts.db")
        try:return {"answer":v51_lab.predict(db,req["name"],req["n"])}
        finally:db.close()
    raise ValueError("Unknown operation")


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("run"))
    sub=parser.add_subparsers(dest="mode",required=True)
    build=sub.add_parser("train")
    build.add_argument("--seed",type=int,default=93206)
    sub.add_parser("request").add_argument("payload",type=json.loads)
    sub.add_parser("evaluate").add_argument("cases",type=Path)
    sub.add_parser("export").add_argument("target",type=Path)
    args=parser.parse_args(argv)
    if args.mode=="train":run(args.root,args.seed)
    elif args.mode=="evaluate":
        from .evaluation import score
        print(json.dumps(score(args.root,args.cases),indent=2))
    elif args.mode=="export":archive(args.root,args.target)
    else:print(json.dumps(request(args.root,args.payload),indent=2,allow_nan=False))

if __name__=="__main__":
    main()

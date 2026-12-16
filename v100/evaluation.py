"""Separate labeled input. No model fitting and no labels passed to the predictor."""
import hashlib
import json
from . import perception,representation


def score(root, path):
    # Restrict the evaluation interface to pure operations. No file paths in examples.
    if path.stat().st_size>8_000_000:raise ValueError("Use shards under 8 MB")
    rows=path.read_bytes()
    results={}
    seen=set()
    rule=json.loads((root/"report.json").read_text())["representation"]["transfer"]["rule"]
    for line in rows.splitlines():
        row=json.loads(line)
        if not isinstance(row,dict) or set(row)!={"task","input","expected"}:
            raise ValueError("Expected task, input, expected")
        task,x=row["task"],row["input"]
        key=json.dumps([task,x],sort_keys=True)
        if key in seen:raise ValueError("Duplicate case")
        seen.add(key)
        if task=="sequence":
            pred=representation.run(rule,x) if rule else "unknown"
        elif task in ("image","audio","series"):
            try:pred=perception.classify(root,x,task)["label"]
            except ValueError:pred="unknown"
        else:
            raise ValueError("Unknown test family")
        stat=results.setdefault(task,{"right":0,"wrong":0,"abstained":0})
        stat["abstained" if pred=="unknown" else "right" if pred==row["expected"] else "wrong"]+=1
    if not seen:raise ValueError("Empty evaluation")
    return {"sha256":hashlib.sha256(rows).hexdigest(),"cases":len(seen),"scores":results}

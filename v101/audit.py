"""Read-only diagnostics for the V100 source journal."""
from pathlib import Path
import json


def analyze(events, given):
    if not isinstance(given,list) or not all(isinstance(x,str) for x in given):
        raise ValueError("Use a list of premise labels")
    rules, verdicts = {}, {}
    for i, row in enumerate(events,1):
        if row["op"] == "rule":
            rules[i] = row
        elif row["op"] == "review" and row["rule"] in rules and type(row["passed"])==bool:
            verdicts[row["rule"]] = row["passed"]
        else:
            raise ValueError("Invalid rule or verdict")
    active = {i:r for i,r in rules.items() if verdicts.get(i,True)}
    known = set(given)
    labels = {k for r in active.values() for k in [*r["needs"],r["head"]]}
    while True:
        more = {r["head"] for r in active.values() if set(r["needs"]) <= known} - known
        if not more:
            break
        known.update(more)
    missing = {str(i):sorted(set(r["needs"])-known) for i,r in active.items() if not set(r["needs"])<=known}
    external = labels-{r["head"] for r in active.values()}
    return dict(revision=len(events), active_nodes=len(labels), active_rules=len(active),
                unreviewed_rule_ids=sorted(set(active)-set(verdicts)),
                accepted_rule_ids=sorted(set(active)&set(verdicts)),
                retracted_rule_ids=sorted(set(rules)-set(active)),
                given=sorted(set(given)), derived=sorted(known-set(given)),
                unreachable=sorted(labels-known), absent_inputs=sorted(external-known),
                missing_by_rule=missing)


def journal(path, given):
    rows = Path(path).read_text().splitlines()
    return analyze([json.loads(row) for row in rows],given)


def demo(root):
    from v100.memory import Memory
    from v100.perception import CLASSES
    memory = Memory(root)
    memory.teach(["signal:rising","source:series"],"trend:up","demo rule 1")
    memory.teach(["trend:up"],"review:trend","demo rule 2")
    bad = memory.teach(["sample:bad"],"sample:accepted","negative control")
    memory.review(bad,False,"counterexample-001")
    for label in CLASSES:
        memory.teach(["signal:"+label],"signal:classified","shape taxonomy")
    # Compare closure to the C engine for a positive case and a missing premise.
    checks = []
    for givens in (["signal:rising","source:series"], ["signal:rising"], []):
        report = analyze(memory.events, givens)
        for node in report["derived"]+report["unreachable"]:
            result = memory.infer(givens,node)
            if (result["status"]=="derived") != (node in report["derived"]):
                raise RuntimeError("C and journal closures disagree")
        checks.append(report)
    return checks

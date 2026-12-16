"""Experiment adapters. Learners can request individual labels from a simulator."""
import random
from .induction import identify, run, learn_all


def pool(seed):
    rng = random.Random(seed)
    rows = [tuple(rng.randint(-5,5) for _ in range(8)) for _ in range(60)]
    rows += [(2,)*8, (0,1)*4, tuple(range(8)), (0,0,0,5,5,5,7,7)]
    tests = [tuple(rng.randrange(101) for _ in range(18)) for _ in range(100)]
    return rows, tests + [(8,)*18, (3,7)*9]


def travel(row):
    return sum(abs(b-a) for a,b in zip(row,row[1:]))


def largest(row):
    return max(abs(v-row[i]) for i,v in enumerate(row[1:]))


def variety(row):
    return len({abs(row[i]-row[i-1]) for i in range(1, len(row))})


def investigate(agent, seed=1747, source="simulated_sensors"):
    """Self-select experiments, freeze a candidate, challenge on independent rows."""
    if source in agent.state.sources:
        return dict(status="already_present", memory=agent.state.audit())
    learned = {}
    macros = []
    trace = {}
    for i, (name, measure) in enumerate([("travel",travel), ("swing",largest), ("variety",variety)]):
        rows, challenge = pool(seed+i)
        observations = {}
        def read(x):
            observations[x] = measure(x)
            return observations[x]
        result = identify(rows, read, macros)
        trace[name] = result
        if result["status"] != "learned":
            continue
        for x in challenge[:8]:
            if read(x) != run(result["rule"], x):
                result["status"] = "rejected"
                break
        if result["status"] == "learned":
            learned[name] = [[list(x),y] for x,y in observations.items()]
            models, macros = learn_all(learned)
            if models[name].get("rule") != result["rule"]:
                del learned[name]
                result["status"] = "ambiguous"
                _, macros = learn_all(learned)
        result["labels"] = len(observations)
    if learned:
        agent.put(source, {"tasks":learned})
    return dict(trace=trace, memory=agent.state.audit())

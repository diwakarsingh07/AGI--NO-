"""Internal evaluations, including the V100 failure seed. No user state is touched."""
import json
from pathlib import Path
import tempfile

from .agent import Agent
from .induction import identify, run
from .lab import investigate, pool, variety
from .reading import document
from .signals import experiment
from . import audit, integer
from v100.representation import train

HERE = Path(__file__).resolve().parent


def sequences():
    results = []
    for seed in (93206, 120000, 120100, 120200, 120300, 120400, 61924, 80173, 99155, 28305):
        examples, test = pool(seed)
        row = {"seed":seed}
        for name, model in (
            ("v100_shallow", train(examples,variety,depth=1)),
            ("v100_deep", train(examples,variety,depth=2)),
            ("v101", identify(examples,variety)),
        ):
            rule = model.get("rule")
            hits = sum(run(rule, x)==variety(x) for x in test) if rule else 0
            row[name] = dict(rule=rule, correct=hits, total=len(test), labels=len(model["probes"]),
                             wrong=len(test)-hits if rule else 0, abstained=0 if rule else len(test))
        results.append(row)
    return results


def language(root):
    a = Agent(root)
    a.put("sample",json.loads((HERE/"sample.json").read_text()))
    # One small handwritten development set. It must stay separate from the lexicon.
    questions = [
        ("In what city does Mira live?", "Gaya"),
        ("Tell me Mira's home town.", "Gaya"),
        ("Please tell me where Mira studies.", "Aurora Academy"),
        ("What school is Mira attending?", "Aurora Academy"),
        ("Which city is Mira's school located in?", "Patna"),
        ("Mira ka school kaun se shehar mein hai?", "Patna"),
        ("Can you name the country of Mira's school?", "India"),
        ("Which nation contains Patna?", "India"),
        ("Where exactly is Aurora Academy located?", "Patna"),
        ("Who is responsible for maintaining Staxr?", "Zoya"),
        ("Tell me who maintains Staxr.", "Zoya"),
        ("What team maintains Staxr?", "Core Lab"),
        ("Which team employs Zoya?", "Core Lab"),
        ("Who penned the book Northern Lights?", "Nila"),
        ("Northern Lights ko kisne likhi?", "Nila"),
        ("Mira rehta kahan hai?", "Gaya"),
        ("Mira ka school kya hai?", "Aurora Academy"),
        ("Which institution educates Mira?", "Aurora Academy"),
        ("In whose care is Staxr?", "Zoya"),
        ("Tell me the writer behind Northern Lights.", "Nila"),
    ]
    negatives = [
        "Who does not maintain Staxr?", "Is Mira based in Patna or Gaya?",
        "Who founded Aurora Academy?", "Who designed Staxr?", "Where does Leena live?",
        "Where did Mira previously live?", "When did Mira start school?",
        "What is the population of Patna?", "Who wrote the review of Northern Lights?",
        "How old is Mira?", "Which school does Mira not attend?", "What is the price of Staxr?",
    ]
    rows = []
    for q,y in questions+[(q,None) for q in negatives]:
        out = a.state.ask(q)
        rows.append(dict(question=q, expected=y, answer=out.get("answer"), status=out["status"]))
    scores = dict(positive=len(questions), correct=sum(r["answer"]==r["expected"] for r in rows[:len(questions)]),
                  wrong=sum(r["answer"] is not None and r["answer"]!=r["expected"] for r in rows[:len(questions)]),
                  negative=len(negatives), false_answers=sum(r["answer"] is not None for r in rows[len(questions):]))
    target = "Which institution educates {}?"
    for subject, campus in [("Avi","Campus A"),("Bina","Campus B"),("Chris","Campus C")]:
        a.feedback("worked_examples",target.format(subject),campus)
    reloaded = Agent(root)
    feedback = {"question":target.format("Mira"), "examples":3,
                "after_restart":reloaded.state.ask(target.format("Mira")).get("answer")}
    return dict(scores=scores, rows=rows, feedback=feedback)


def transfer(root):
    a = Agent(root)
    domains = [
        ("package","owner","group","support","Which group handles {a}?"),
        ("book","writer","imprint","printer","Who publishes {a}?"),
        ("station","line","area","region","Which zone covers {a}?"),
    ]
    result = {}
    for name,r,s,t,q in domains:
        data = []
        for i in range(24):
            subject, via, end = name+str(i), r+str(i), s+str(i)
            data.extend([[subject,r,via],[via,s,end]])
            if i < 4:
                data.append([subject,t,end])
        a.put(name, {"facts":data, "questions":[[q,[t]]]})
        correct = 0
        for i in range(4,24):
            ans = a.state.ask(q.format(a=name+str(i)))
            correct += ans.get("answer")==s+str(i) and ans["status"]=="predicted"
        result[name] = dict(correct=correct, total=20)
    return result


def code_questions(root):
    a = Agent(root)
    for file in ["agent","graph","language","induction","signals"]:
        a.put(file, document(HERE/(file+".py")))
    questions = {"Agent":"agent", "Graph":"graph", "Reader":"language", "Passages":"language",
                 "check":"induction", "identify":"induction", "improve":"signals",
                 "classify":"signals", "learn_all":"induction", "State":"agent"}
    rows = {}
    for name, module in questions.items():
        got = a.state.ask(f"In which file is {name} defined?")
        rows[name] = {"answer":got.get("answer"),"expected":module+".py"}
    return dict(correct=sum(v["answer"]==v["expected"] for v in rows.values()), total=len(rows), rows=rows)


def evaluate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = {"sequence":sequences(), "language":language(root/"language"),
               "structure":transfer(root/"transfer"), "code":code_questions(root/"code")}
        out["integer"] = integer.benchmark()
        out["graph"] = audit.demo(root/"audit")
        a = Agent(root/"lab")
        report = investigate(a)
        x = Agent(root/"lab")
        out["lab"] = dict(trace=report["trace"], macros=x.state.macros,
                          replay=x.state.predict("variety",[2,5,2,5]))
        (root/"network").mkdir()
        out["neural"] = experiment(root/"network")
        return out

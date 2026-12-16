"""CLI, interactive questions and JSON request transport."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from .agent import Agent
from .lab import investigate
from .reading import document
from . import signals

HERE = Path(__file__).resolve().parent


def request(agent, data):
    if not isinstance(data, dict):
        raise ValueError("Supply a JSON object")
    op = data["op"]
    if op == "induce-integer":
        from .integer import synthesize, FIT, CHECK, apply
        fit, checks = data["fit"], data["checks"]
        if not isinstance(fit,list) or not isinstance(checks,list):
            raise ValueError("Expected two lists of labels")
        paths, work = synthesize({"input":dict(zip(FIT,fit,strict=True))},
                                 {"input":dict(zip(CHECK,checks,strict=True))})
        if "input" not in paths:
            return dict(status="unknown", attempts=work)
        if type(data["query"])!=int:
            raise ValueError("Integer query required")
        return dict(status="predicted", attempts=work, program=paths["input"],
                    answer=apply(paths["input"],data["query"]))
    if op == "ask":
        return agent.state.ask(data["text"])
    if op == "query":
        path = data["path"]
        if not isinstance(path, list) or not 1 <= len(path) <= 5 or not all(isinstance(x,str) for x in path):
            raise ValueError("Use 1..5 relations")
        return agent.state.graph.follow(data["subject"], path)
    if op == "put":
        if not isinstance(data["data"], dict):
            raise ValueError("Supply the full source record")
        return agent.put(data["source"], data["data"])
    if op == "feedback":
        return agent.feedback(data["source"], data["question"], data["answer"])
    if op == "restore":
        return agent.restore(data["source"], data["revision"])
    if op == "retract":
        return agent.put(data["source"], None)
    if op == "predict":
        return agent.state.predict(data["task"], data["values"])
    if op == "observe":
        return signals.observe(agent.root, data["values"], data.get("kind","series"))
    if op == "audit":
        return agent.state.audit()
    if op == "investigate":
        return investigate(agent)
    raise ValueError("Unsupported operation")


def emit(x):
    print(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2))


def interact(agent):
    print("Ask a question, /audit, /tell SOURCE sentence, /feedback SOURCE question | answer, or /quit.")
    for line in sys.stdin:
        s = line.strip()
        if s == "/quit":
            break
        if not s:
            continue
        try:
            if s.startswith("/tell "):
                _, src, text = s.split(" ",2)
                agent.put(src, {"statements":[text]})
                print("Saved source",src)
                continue
            if s.startswith("/feedback "):
                _, src, rest = s.split(" ",2)
                question, answer = rest.split("|",1)
                result = agent.feedback(src,question.strip(),answer.strip())
                emit(result["unresolved_lessons"])
                continue
            if s == "/audit":
                emit(agent.state.audit())
                continue
            result = agent.state.ask(s)
            if "answer" in result:
                print(result["answer"], f"({result['status']})")
                for e in result["proof"]:
                    print(" ", e["subject"], e["relation"], e["value"], e["sources"])
            else:
                emit(result)
        except ValueError as exc:
            print(str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("local101"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("chat", "demo", "audit", "investigate", "improve", "revert-model", "evaluate"):
        sub.add_parser(name)
    for name in ("ask", "request"):
        sub.add_parser(name).add_argument("text")
    for name in ("learn", "read", "tell"):
        p = sub.add_parser(name)
        p.add_argument("source")
        p.add_argument("value")
    audit = sub.add_parser("audit-graph")
    audit.add_argument("journal")
    audit.add_argument("--given",nargs="*",default=[])
    args = parser.parse_args(argv)
    if args.cmd == "audit-graph":
        from .audit import journal
        emit(journal(args.journal,args.given))
        return
    if args.cmd == "evaluate":
        from .evaluate import evaluate
        emit(evaluate())
        return
    root = args.root
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (root/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.cmd == "improve":
                emit(signals.improve(root))
                return
            if args.cmd == "revert-model":
                os.replace(root/"previous.npz", root/"signal.npz")
                emit({"status":"restored"})
                return
            agent = Agent(root)
            if args.cmd == "chat":
                return interact(agent)
            if args.cmd == "demo":
                if "fictional" not in agent.state.sources:
                    agent.put("fictional", json.loads((HERE/"sample.json").read_text()))
                emit(agent.state.ask("Where is Mira's school located?"))
            elif args.cmd == "ask":
                emit(agent.state.ask(args.text))
            elif args.cmd == "request":
                emit(request(agent,json.loads(args.text)))
            elif args.cmd == "tell":
                emit(agent.put(args.source, {"statements":[args.value]}))
            elif args.cmd == "read":
                emit(agent.put(args.source, document(args.value)))
            elif args.cmd == "learn":
                data = json.loads(Path(args.value).read_text())
                emit(request(agent, dict(op="put", source=args.source, data=data)))
            else:
                emit(request(agent, dict(op=args.cmd)))
        except (OSError, ValueError, TypeError, SyntaxError, KeyError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()

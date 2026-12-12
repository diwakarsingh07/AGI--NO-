"""CLI for controlled observations supplied by a simulator or local driver."""

import json
from pathlib import Path

from learning.discovery import Discovery


def configure(commands):
    lab = commands.add_parser("lab", help="Learn discrete effects from paired trials")
    actions = lab.add_subparsers(dest="operation", required=True)
    register = actions.add_parser("register")
    register.add_argument("domain")
    register.add_argument("fields", nargs="+")
    plan = actions.add_parser("plan")
    for field in ("domain", "start", "goal"):
        plan.add_argument(field)
    for name in ("inspect", "observe", "predict", "history"):
        command = actions.add_parser(name)
        command.add_argument("domain")
        command.add_argument("action")
        if name in ("observe", "predict"):
            command.add_argument("state")
        if name == "observe":
            command.add_argument("control")
            command.add_argument("outcome")
            command.add_argument("--source", required=True)
            command.add_argument("--version", required=True, type=int)
        if name == "inspect":
            command.add_argument("--uniform", dest="transfer", action="store_false")
    actions.add_parser("files-demo")
    fit = actions.add_parser("infer-states")
    fit.add_argument("name")
    fit.add_argument("file")
    predict = actions.add_parser("sequence")
    predict.add_argument("name")
    predict.add_argument("sequence")
    for name in ("invent", "explain", "forecast", "audit", "route"):
        command = actions.add_parser(name)
        command.add_argument("domain")
        if name == "route":
            command.add_argument("start")
            command.add_argument("goal")
            continue
        command.add_argument("action")
        if name == "invent":
            command.add_argument("file")
            command.add_argument(
                "--factor",
                action="store_true",
                help="Search complete input projections",
            )
            command.add_argument("--max-cost", type=int, default=5)
            command.add_argument("--budget", type=int, default=120000)
            command.add_argument("--no-transfer", dest="transfer", action="store_false")
        if name in ("forecast", "audit"):
            command.add_argument("state")
        if name == "audit":
            command.add_argument("actual")
            command.add_argument("--source", required=True)
            command.add_argument("--version", type=int, required=True)


def read_data(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf8"))
    except OSError as error:
        raise ValueError(str(error)) from error


def execute(graph, args):
    if args.operation == "infer-states":
        from cognition.predictive_states import fit_machine

        return fit_machine(graph, args.name, read_data(args.file))
    if args.operation == "sequence":
        from cognition.predictive_states import load_machine

        return load_machine(graph, args.name).predict(args.sequence)
    if args.operation == "files-demo":
        from benchmarks.filesystem import run

        return run(graph)
    params = {
        key: value
        for key, value in vars(args).items()
        if key not in ("db", "operation", "command")
    }
    if args.operation in ("invent", "explain", "forecast", "audit", "route"):
        from learning.programs import Programs

        programs = Programs(graph)
        if args.operation == "invent":
            data = read_data(params.pop("file"))
            return programs.fit(data=data, **params)
        if args.operation == "explain":
            return programs.describe(**params)
        return getattr(programs, args.operation)(**params)
    lab = Discovery(graph)
    if args.operation == "register":
        lab.register(**params)
        return {"fields": lab.fields(args.domain)}
    if args.operation == "predict":
        return {"prediction": lab.predict(**params)}
    return getattr(lab, args.operation)(**params)

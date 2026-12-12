"""CLI for controlled observations supplied by a simulator or local driver."""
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


def execute(graph, args):
    if args.operation == "files-demo":
        from benchmarks.filesystem import run
        return run(graph)
    lab = Discovery(graph)
    params = {key: value for key,value in vars(args).items()
              if key not in ("db", "operation", "command")}
    if args.operation == "register":
        lab.register(**params)
        return {"fields": lab.fields(args.domain)}
    if args.operation == "predict":
        return {"prediction": lab.predict(**params)}
    return getattr(lab, args.operation)(**params)

"""Train, measure, remember and investigate in a scoped workspace."""

from cognition.investigator import Investigator, file_probe, parse_question


def configure(commands):
    root = commands.add_parser("inquiry", help="Learn and investigate comparisons")
    sub = root.add_subparsers(dest="operation", required=True)
    train = sub.add_parser("train")
    train.add_argument("--model", default="relations.pt")
    train.add_argument("--language", default="narrator.pt")
    train.add_argument("--corpus", help="Optional local prompt/answer JSONL")
    adapt = sub.add_parser("adapt")
    adapt.add_argument("--model", default="relations.pt")
    adapt.add_argument("--output", default="adapted.pt")
    teach = sub.add_parser("teach")
    teach.add_argument("scope")
    teach.add_argument("facts", nargs="+", help="Directed edges e.g. A,B B,C")
    teach.add_argument("--kind", choices=["size", "order"], default="order")
    teach.add_argument("--source", default="user")
    measure = sub.add_parser("measure")
    measure.add_argument("scope")
    measure.add_argument("folder")
    measure.add_argument("left")
    measure.add_argument("right")
    ask = sub.add_parser("ask")
    ask.add_argument("scope")
    ask.add_argument("question")
    ask.add_argument("--model")
    ask.add_argument("--language")
    ask.add_argument("--folder")
    ask.add_argument("--budget", type=int, default=2)
    chat = sub.add_parser("chat")
    chat.add_argument("folder")
    chat.add_argument("scope")
    chat.add_argument("prompt")
    chat.add_argument("--model")
    write = sub.add_parser("write")
    write.add_argument("prompt")
    write.add_argument("--language", default="narrator.pt")


def execute(graph, args):
    agent = Investigator(graph)
    if args.operation == "teach":
        return agent.teach(
            args.scope, args.kind, [s.split(",") for s in args.facts], args.source
        )
    if args.operation == "measure":
        return agent.measure(args.scope, args.folder, args.left, args.right)
    if args.operation != "ask" or args.model or args.language:
        import torch

        torch.set_num_threads(1)
        from neural.narration import context, draft, train_text
        from neural.relations import load_relations, save_relations
    if args.operation == "chat":
        from neural.local_chat import LocalChat

        return LocalChat(args.folder).reply(
            agent,
            args.scope,
            args.prompt,
            load_relations(args.model) if args.model else None,
        )
    if args.operation == "adapt":
        from neural.replay import adapt

        return adapt(agent, args.model, args.output)
    if args.operation == "train":
        return {
            **save_relations(args.model),
            **train_text(args.language, corpus=args.corpus),
        }
    if args.operation == "write":
        return {"unverified_draft": draft(args.language, args.prompt)}
    kind, _ = parse_question(args.question)
    if args.folder and kind != "size":
        raise ValueError("Folder experiments require size comparisons")
    result = agent.investigate(
        args.scope,
        args.question,
        model=load_relations(args.model) if args.model else None,
        probe=file_probe(args.folder) if args.folder else None,
        budget=args.budget,
    )
    if args.language:
        result["unverified_draft"] = draft(
            args.language, context(result["verdict"], kind)
        )
    return result

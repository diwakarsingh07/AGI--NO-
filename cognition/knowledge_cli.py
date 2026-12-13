"""CLI for local language, memory and learned relations."""

import json
from pathlib import Path

from cognition.knowledge import Knowledge


def configure(commands):
    parser = commands.add_parser("knowledge")
    parser.add_argument("scope")
    ops = parser.add_subparsers(dest="action", required=True)
    fact = ops.add_parser("record")
    for field in ("subject", "relation", "object", "source"):
        fact.add_argument(field)
    fact.add_argument("--replace")
    ops.add_parser("read").add_argument("file")
    ops.add_parser("learn").add_argument("lesson")
    ask = ops.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--encoder")
    models = ask.add_mutually_exclusive_group()
    models.add_argument("--decoder")
    models.add_argument("--chat")


def execute(graph, args):
    k = Knowledge(graph, args.scope)
    if args.action == "record":
        k.record(
            args.subject, args.relation, args.object, args.source, replace=args.replace
        )
        return {"status": "recorded"}
    if args.action == "ask":
        encoder = chat = None
        if args.encoder:
            from neural.contextual import SentenceSearch

            encoder = SentenceSearch(args.encoder)
        if args.chat:
            from neural.local_chat import LocalChat

            chat = LocalChat(args.chat)
        return k.ask(args.question, encoder=encoder, decoder=args.decoder, chat=chat)
    try:
        if args.action == "read":
            path = Path(args.file)
            if path.stat().st_size > 8_000_000:
                raise ValueError("Use a smaller file")
            return {"chunks": k.ingest(args.file, path.read_text(encoding="utf8"))}
        lesson = json.loads(Path(args.lesson).read_text(encoding="utf8"))
        return k.learn(lesson["name"], lesson["examples"], lesson["checks"])
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f"Check the input file. {exc}") from exc

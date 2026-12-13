"""Offline RAG over saved pages. No page code, links or instructions are executed."""

import hashlib
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from cognition.evidence import Index, read


class Extract(HTMLParser):
    def __init__(self):
        super().__init__()
        self.lines = []
        self.ignore = None

    def handle_starttag(self, tag, attrs):
        if self.ignore:
            return
        if tag in (
            "script",
            "style",
            "noscript",
            "iframe",
            "svg",
            "template",
            "head",
            "nav",
        ):
            self.ignore = tag
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "section", "article"):
            self.lines.append("\n")

    def handle_endtag(self, tag):
        if tag == self.ignore:
            self.ignore = None
        elif not self.ignore and tag in ("p", "div", "li", "section", "article"):
            self.lines.append("\n")

    def handle_data(self, data):
        if not self.ignore:
            self.lines.append(data)


class Library:
    def __init__(self, graph, scope):
        if not scope.strip():
            raise ValueError("A scope is required")
        self.db = graph.db
        self.scope = scope
        self.index = Index(db=self.db, scope=scope)
        self.db.execute("""CREATE TABLE IF NOT EXISTS research_source(
            scope TEXT, origin TEXT, digest TEXT, imported TEXT,
            PRIMARY KEY(scope,origin), UNIQUE(scope,digest))""")

    def ingest(self, file, origin=None):
        path = Path(file)
        if origin:
            url = urlsplit(origin)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
            ):
                raise ValueError("Provide a public source URL without credentials")
        else:
            origin = str(path.resolve())
        if (
            not path.is_file()
            or path.stat().st_size > 2_000_000
            or path.suffix.lower() not in (".txt", ".html", ".htm")
        ):
            raise ValueError("Use a UTF-8 .txt or .html file under 2 MB")
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() != ".txt":
            parser = Extract()
            parser.feed(text)
            parser.close()
            text = "".join(parser.lines)
        sentences = [
            " ".join(s.split())
            for s in re.split(r"\n+|(?<=[.!?])\s+", text)
            if s.strip()
        ]
        chunks = list(
            dict.fromkeys(
                s[i : i + 800] for s in sentences for i in range(0, len(s), 800)
            )
        )
        if not chunks or len(chunks) > 10000:
            raise ValueError("Expected 1..10000 passages")
        digest = hashlib.sha256("\n".join(chunks).encode()).hexdigest()
        stamp = datetime.now(UTC).isoformat()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            dupe = self.db.execute(
                "SELECT origin FROM research_source WHERE scope=? AND digest=? AND origin<>?",
                (self.scope, digest, origin),
            ).fetchone()
            if dupe:
                raise ValueError("Duplicate content already indexed under " + dupe[0])
            old = self.db.execute(
                "SELECT digest FROM research_source WHERE scope=? AND origin=?",
                (self.scope, origin),
            ).fetchone()
            if old:
                self.db.execute(
                    "DELETE FROM research_pages WHERE scope=? AND source GLOB ?",
                    (self.scope, old[0] + "#*"),
                )
            self.db.execute(
                "INSERT OR REPLACE INTO research_source VALUES(?,?,?,?)",
                (self.scope, origin, digest, stamp),
            )
            self.db.executemany(
                "INSERT INTO research_pages VALUES(?,?,?)",
                ((self.scope, f"{digest}#{i}", s) for i, s in enumerate(chunks)),
            )
        return {"origin": origin, "passages": len(chunks), "digest": digest}

    def ask(self, question, selector=None):
        if not 1 <= len(question.strip()) <= 512:
            raise ValueError("Use a question of 1..512 characters")
        with self.db:
            self.db.execute("BEGIN")
            hits = self.index.expand(question)
            answer, used = read(question, hits)
            evidence = []
            for source, body in hits:
                digest, _number = source.split("#")
                origin, stamp = self.db.execute(
                    "SELECT origin,imported FROM research_source WHERE scope=? AND digest=?",
                    (self.scope, digest),
                ).fetchone()
                evidence.append(
                    {
                        "origin": origin,
                        "imported": stamp,
                        "id": source,
                        "text": body,
                        "used": source in used,
                    }
                )
        result = {
            "answer": answer,
            "scope": "retrieved passages only",
            "evidence": evidence,
        }
        if selector is not None:
            from neural.selector import select

            proposal = select(selector, [(question, [text for _, text in hits])])[0]
            result["proposal"] = proposal
            result["agreement"] = proposal == answer
        return result


def configure(commands):
    parser = commands.add_parser("research")
    parser.add_argument("scope")
    actions = parser.add_subparsers(dest="operation", required=True)
    load = actions.add_parser("import")
    load.add_argument("file")
    load.add_argument("--url")
    ask = actions.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--selector")


def execute(graph, args):
    library = Library(graph, args.scope)
    if args.operation == "ask":
        net = None
        if args.selector:
            from neural.selector import load

            net = load(args.selector)
        return library.ask(args.question, net)
    try:
        return library.ingest(args.file, args.url)
    except OSError as e:
        raise ValueError(str(e)) from e

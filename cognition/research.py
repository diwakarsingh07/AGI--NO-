"""Offline reasoning over local sources. No page code, links or instructions are executed."""

import hashlib
import json
import re
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from cognition.evidence import Index
from cognition.paths import claim
from cognition.phrasing import resolve, taught
from cognition.vector_store import fuse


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


def extract(text, html):
    if html:
        parser = Extract()
        parser.feed(text)
        parser.close()
        text = "".join(parser.lines)
    sentences = [
        " ".join(s.split()) for s in re.split(r"\n+|(?<=[.!?])\s+", text) if s.strip()
    ]
    chunks = list(
        dict.fromkeys(s[i : i + 800] for s in sentences for i in range(0, len(s), 800))
    )
    return chunks


class Library:
    def __init__(self, graph, scope):
        if not scope.strip():
            raise ValueError("A scope is required")
        self.db = graph.db
        self.scope = scope
        self.index = Index(db=self.db, scope=scope)
        for ddl in (
            """research_induced(scope TEXT PRIMARY KEY,model TEXT)""",
            """research_phrase(scope TEXT,pattern TEXT,route TEXT,labels TEXT,PRIMARY KEY(scope,pattern))""",
            """research_source(scope TEXT,origin TEXT,digest TEXT,imported TEXT,
                PRIMARY KEY(scope,origin), UNIQUE(scope,digest))""",
            """research_history(id INTEGER PRIMARY KEY,scope TEXT,origin TEXT,digest TEXT,
                imported TEXT,publisher TEXT,published TEXT,chunks TEXT,restored_from INTEGER)""",
            """research_fact(scope TEXT,subject TEXT,role TEXT,value TEXT,source TEXT,
                PRIMARY KEY(scope,source))""",
            """research_vector(scope TEXT,model TEXT,source TEXT,vector BLOB,
                PRIMARY KEY(scope,model,source)) WITHOUT ROWID""",
        ):
            self.db.execute("CREATE TABLE IF NOT EXISTS " + ddl)
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS research_path ON research_fact(scope,subject,role,value)"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS research_versions ON research_history(scope,origin,id)"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS research_vector_src ON research_vector(scope,source)"
        )
        # Backfill pre-upgrade scopes once without touching their content identifiers.
        with self.db:
            old = self.db.execute(
                """SELECT origin,digest,imported FROM research_source s WHERE scope=?
                AND NOT EXISTS(SELECT 1 FROM research_history h WHERE h.scope=s.scope AND h.origin=s.origin)""",
                (scope,),
            ).fetchall()
            for origin, digest, stamp in old:
                if not self.db.in_transaction:
                    self.db.execute("BEGIN IMMEDIATE")
                current = self._active(origin)
                if current != digest or self._latest(origin):
                    continue
                chunks = [
                    x[0]
                    for x in self.db.execute(
                        """SELECT body FROM research_pages
                    WHERE scope=? AND source GLOB ? ORDER BY CAST(substr(source,66) AS INTEGER)""",
                        (scope, digest + "#*"),
                    )
                ]
                self._archive(origin, digest, stamp, chunks, None, None, None)
                self._facts(digest, chunks)

    def _active(self, origin):
        row = self.db.execute(
            "SELECT digest FROM research_source WHERE scope=? AND origin=?",
            (self.scope, origin),
        ).fetchone()
        return row[0] if row else None

    def _latest(self, origin):
        return self.db.execute(
            "SELECT max(id) FROM research_history WHERE scope=? AND origin=?",
            (self.scope, origin),
        ).fetchone()[0]

    def _archive(self, origin, digest, stamp, chunks, publisher, published, restored):
        return self.db.execute(
            "INSERT INTO research_history VALUES(NULL,?,?,?,?,?,?,?,?)",
            (
                self.scope,
                origin,
                digest,
                stamp,
                publisher,
                published,
                json.dumps(chunks),
                restored,
            ),
        ).lastrowid

    def _facts(self, digest, chunks):
        self.db.executemany(
            "INSERT INTO research_fact VALUES (?,?,?,?,?)",
            (
                (self.scope, *fact, f"{digest}#{i}")
                for i, t in enumerate(chunks)
                if (fact := claim(t))
            ),
        )

    def history(self, origin):
        return [
            dict(
                zip(
                    (
                        "revision",
                        "digest",
                        "imported",
                        "publisher",
                        "published",
                        "restored_from",
                    ),
                    r,
                )
            )
            for r in self.db.execute(
                """SELECT id,digest,imported,publisher,published,restored_from
            FROM research_history WHERE scope=? AND origin=? ORDER BY id DESC""",
                (self.scope, origin),
            )
        ]

    def rollback(self, revision):
        row = self.db.execute(
            """SELECT origin,chunks,publisher,published FROM research_history
            WHERE scope=? AND id=?""",
            (self.scope, revision),
        ).fetchone()
        if not row:
            raise ValueError("Unknown revision in this scope")
        origin, data, publisher, published = row
        return self.store(origin, json.loads(data), publisher, published, revision)

    def ingest(self, file, origin=None, publisher=None, published=None):
        path = Path(file)
        if origin:
            url = urlsplit(origin)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
            ):
                raise ValueError("Provide a source URL without credentials")
        else:
            origin = str(path.resolve())
        if (
            not path.is_file()
            or path.stat().st_size > 2000000
            or path.suffix.lower() not in (".txt", ".html", ".htm")
        ):
            raise ValueError("Use a UTF-8 .txt or .html file under 2 MB")
        return self.store(
            origin,
            extract(path.read_text(encoding="utf8"), path.suffix.lower() != ".txt"),
            publisher,
            published,
        )

    def store(
        self,
        origin,
        chunks,
        publisher=None,
        published=None,
        restored=None,
    ):
        if (
            not origin
            or not 1 <= len(chunks) <= 10000
            or any(
                not c.strip() or len(c) > 800 or "\n" in c or "\x00" in c
                for c in chunks
            )
        ):
            raise ValueError("Expected 1..10000 nonempty passages up to 800 characters")
        if published:
            date.fromisoformat(published)
        digest = hashlib.sha256("\n".join(chunks).encode()).hexdigest()
        stamp = datetime.now(timezone.utc).isoformat()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            dupe = self.db.execute(
                "SELECT origin FROM research_source WHERE scope=? AND digest=? AND origin<>?",
                (self.scope, digest, origin),
            ).fetchone()
            if dupe:
                raise ValueError("Duplicate content already indexed under " + dupe[0])
            old = self._active(origin)
            if old and old != digest:
                for table in ("research_fact", "research_pages"):
                    self.db.execute(
                        f"DELETE FROM {table} WHERE scope=? AND source GLOB ?",
                        (self.scope, old + "#*"),
                    )
            if old != digest:
                self.db.executemany(
                    "INSERT INTO research_pages VALUES (?,?,?)",
                    ((self.scope, f"{digest}#{i}", s) for i, s in enumerate(chunks)),
                )
                self._facts(digest, chunks)
            self.db.execute(
                "INSERT OR REPLACE INTO research_source VALUES(?,?,?,?)",
                (self.scope, origin, digest, stamp),
            )
            revision = self._archive(
                origin, digest, stamp, chunks, publisher, published, restored
            )
        return {
            "origin": origin,
            "passages": len(chunks),
            "digest": digest,
            "revision": revision,
        }

    def ask(
        self,
        question,
        selector=None,
        *,
        vectors=None,
        ordered=None,
        budget=6,
        induced=False,
        nested=False,
    ):
        if not 1 <= len(question.strip()) <= 512 or not 1 <= budget <= 6:
            raise ValueError(
                "Use a question of 1..512 characters and a 1..6 hop budget"
            )
        if vectors and (vectors.scope != self.scope or vectors.db is not self.db):
            raise ValueError("Mismatched vector scope")

        with self.db:
            self.db.execute("BEGIN")
            try:
                if nested:
                    from cognition.nesting import infer

                    answer, trace, status = infer(self, question, budget)
                elif induced:
                    from cognition.grounded import infer

                    answer, trace, status = infer(self, question, budget)
                else:
                    answer, trace, status = resolve(self, question, budget)
            except OverflowError:
                answer, trace, status = "UNKNOWN", [], "evidence_limit"
            ids = list(dict.fromkeys(s for step in trace for s in step["sources"]))
            hits = self.index.expand(question)
            if vectors:
                hits = fuse(hits, vectors.search(question, 10))
            sources = list(dict.fromkeys(ids + [s for s, _ in hits]))[
                : max(5, len(ids))
            ]
            evidence = []
            if sources:
                marks = ",".join("?" for _ in sources)
                texts = dict(
                    self.db.execute(
                        "SELECT source,body FROM research_pages WHERE scope=? AND source IN ("
                        + marks
                        + ")",
                        (self.scope, *sources),
                    )
                )
            for source in sources:
                digest, number = source.split("#")
                origin, stamp, publisher, published, revision = self.db.execute(
                    """SELECT s.origin,s.imported,h.publisher,h.published,h.id
                    FROM research_source s JOIN research_history h ON h.scope=s.scope AND h.origin=s.origin
                    WHERE s.scope=? AND s.digest=? ORDER BY h.id DESC LIMIT 1""",
                    (self.scope, digest),
                ).fetchone()
                body = texts[source]
                evidence.append(
                    {
                        "origin": origin,
                        "imported": stamp,
                        "id": source,
                        "text": body,
                        "used": source in ids,
                        "revision": revision,
                        "publisher": publisher,
                        "published": published,
                        "section": int(number) + 1,
                        "sha256": hashlib.sha256(body.encode()).hexdigest(),
                    }
                )
        result = {
            "answer": answer,
            "status": status,
            "scope": "active controlled assertions only",
            "steps": trace,
            "evidence": evidence,
        }
        if induced and status == "uncertain_order":
            result["clarification"] = (
                "Which relationship should I follow first from the named subject?"
            )
        if selector is not None or ordered is not None:
            # Independent proposal uses retrieval only, never the verified path or IDs.
            docs = [body for _, body in hits]
            if ordered is not None:
                proposal = ordered.answer(question, docs)
            else:
                from neural.selector import select

                proposal = select(selector, [(question, docs)])[0]
            result.update(proposal=proposal, agreement=proposal == answer)
        return result


def configure(commands):
    parser = commands.add_parser("research")
    parser.add_argument("scope")
    actions = parser.add_subparsers(dest="operation", required=True)
    for name in ("nest", "transfer"):
        actions.add_parser(name).add_argument("lesson", type=Path)
    load = actions.add_parser("import")
    load.add_argument("file")
    load.add_argument("--url")
    load.add_argument("--publisher")
    load.add_argument("--published")
    actions.add_parser("extend").add_argument("lesson", type=Path)
    actions.add_parser("discover").add_argument("lesson", type=Path)
    actions.add_parser("phrase").add_argument("lesson", type=Path)
    actions.add_parser("teach").add_argument("lesson", type=Path)
    apply = actions.add_parser("apply")
    apply.add_argument("name")
    apply.add_argument("subject")
    apply.add_argument("--aliases", default="{}")
    actions.add_parser("history").add_argument("origin")
    actions.add_parser("rollback").add_argument("revision", type=int)
    actions.add_parser("embed").add_argument("encoder")
    ask = actions.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--encoder")
    ask.add_argument("--budget", type=int, default=6)
    group = ask.add_mutually_exclusive_group()
    group.add_argument("--selector")
    group.add_argument("--ordered")
    group.add_argument("--nested", action="store_true")
    group.add_argument("--induced", action="store_true")


def execute(graph, args):
    lib = Library(graph, args.scope)
    op = args.operation
    try:
        if op in {"nest", "transfer"}:
            from cognition.analogies import transfer
            from cognition.nesting import teach

            if not args.lesson.is_file() or args.lesson.stat().st_size > 65536:
                raise ValueError("Supply a lesson up to 64 KiB")
            data = json.loads(args.lesson.read_text(encoding="utf8"))
            return transfer(data) if op == "transfer" else teach(lib, data)
        if op == "import":
            return lib.ingest(args.file, args.url, args.publisher, args.published)
        if op in {"teach", "apply", "phrase", "discover", "extend"}:
            from cognition.relational_rules import Rules

            rules = Rules(lib)
            if op in {"teach", "phrase", "discover", "extend"}:
                if not args.lesson.is_file() or args.lesson.stat().st_size > 65536:
                    raise ValueError("Expected a lesson file up to 64 KiB")
                lesson = json.loads(args.lesson.read_text(encoding="utf8"))
                if op in ("discover", "extend"):
                    from cognition.grounded import induce

                    return induce(lib, lesson, extend=op == "extend")
                return taught(lib, lesson) if op == "phrase" else rules.teach(lesson)
            return rules.apply(args.name, args.subject, json.loads(args.aliases))
        if op == "history":
            return lib.history(args.origin)
        if op == "rollback":
            return lib.rollback(args.revision)
        vectors = None
        if args.encoder:
            from cognition.vector_store import Vectors

            vectors = Vectors.local(graph.db, args.scope, args.encoder)
            if op == "embed":
                return {"model": vectors.key, "indexed": vectors.build()}
        net = ordered = None
        if args.selector:
            from neural.selector import load

            net = load(args.selector)
        if args.ordered:
            from neural.ordered import load

            ordered = load(args.ordered)
        return lib.ask(
            args.question,
            net,
            vectors=vectors,
            ordered=ordered,
            budget=args.budget,
            induced=args.induced,
            nested=args.nested,
        )
    except (OSError, ImportError) as e:
        raise ValueError(str(e)) from e

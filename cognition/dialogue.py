"""Ground short comparison utterances in the existing scoped evidence graph."""

import json
import re
from itertools import pairwise

from cognition.investigator import Investigator, answer_text, gap
from cognition.reasoning import chain, order

# Every edge runs from earlier to later or smaller to larger.
PHRASES = {}
for kind, reverse, words in (
    ("order", False, "before|earlier than|precedes|precede|ahead of"),
    ("order", True, "after|later than|follows|follow"),
    ("size", False, "smaller than|less than"),
    ("size", True, "larger than|bigger than|greater than"),
):
    for word in words.split("|"):
        PHRASES[word] = (kind, reverse)

RESERVED = {
    "it",
    "this",
    "that",
    "they",
    "he",
    "she",
    "him",
    "her",
    "those",
    "these",
    "them",
    "which",
    "what",
    "who",
    "when",
    "why",
    "how",
    "is",
    "was",
    "are",
    "does",
    "do",
    "did",
    "can",
    "could",
    "will",
    "would",
    "should",
    "maybe",
    "perhaps",
    "if",
    "never",
    "not",
    "no",
    "yes",
    "and",
    "or",
    "then",
}
AUX = r"(?:(?:comes?|happens?|occurs?|runs?|starts?|is|was|goes|went|came) )?"
ENTITY = r"\w{1,64}"


class Clarify(ValueError):
    pass


def entity(name):
    if name.lower() in RESERVED:
        raise Clarify(
            f"Which item does '{name}' refer to? Repeat the sentence with its name."
        )
    return name


def split_relation(text):
    match = re.fullmatch(rf"({ENTITY}) (.+) ({ENTITY})", text)
    if not match:
        raise Clarify(
            "Use two single-word names, for example 'Build comes before Test'."
        )
    return entity(match[1]), match[2].lower(), entity(match[3])


def parse(text, phrases):
    question = text.endswith("?")
    body = text.removesuffix("?").strip()
    polite = re.match(
        r"^(?:can you tell me|do you know|please tell me) (?:if|whether) ",
        body,
        re.IGNORECASE,
    )
    if polite:
        body = body[polite.end() :]
        question = True
    wh = re.fullmatch(
        rf"(?:which|what) (?:comes|is|happens|runs) (first|last|earlier|later|smaller|larger|bigger),? (?:between )?({ENTITY}) (?:or|and) ({ENTITY})",
        body,
        re.IGNORECASE,
    )
    if wh:
        word = wh[1].lower()
        kind = "size" if word in ("smaller", "larger", "bigger") else "order"
        a, b = entity(wh[2]), entity(wh[3])
        if word in ("last", "later", "larger", "bigger"):
            return "choose_last", kind, a, b
        return "choose", kind, a, b
    prefix = re.match(r"^(?:is|was|does|did) ", body, re.IGNORECASE)
    if prefix:
        body = body[prefix.end() :]
        question = True
    a, phrase, b = split_relation(body)
    if phrase not in phrases:
        phrase = re.sub("^" + AUX, "", phrase)
    if phrase not in phrases:
        raise Clarify(
            "I don't know that comparison. Use 'before', 'after', 'smaller than' or 'larger than'."
        )
    kind, reverse = phrases[phrase]
    if reverse:
        a, b = b, a
    return "ask" if question else "tell", kind, a, b


class Dialogue:
    def __init__(self, graph):
        self.agent = Investigator(graph)
        self.db = graph.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS wording(
                scope TEXT, phrase TEXT, kind TEXT, reverse INTEGER,
                example TEXT, PRIMARY KEY(scope,phrase));
            CREATE TABLE IF NOT EXISTS pending_comparison(
                scope TEXT PRIMARY KEY, query TEXT NOT NULL);
        """)

    def turn(self, scope, text):
        text = " ".join(text.split())
        if not scope.strip() or not text or len(text) > 1500 or len(scope) > 100:
            raise ValueError(
                "Use a scope of 1..100 characters and a message of 1..1500"
            )
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                return self._turn(scope, text)
        except Clarify as e:
            return {"verdict": "CLARIFY", "response": str(e)}

    def _learn(self, scope, example, phrases):
        a, phrase, b = split_relation(example)
        if (
            len(phrase) > 60
            or not re.fullmatch(r"[a-z]+(?: [a-z]+){0,4}", phrase)
            or set(phrase.split()) & RESERVED
            or re.search(
                r"\b(?:without|unless|nor|neither|cannot|possibly|probably)\b", phrase
            )
        ):
            raise Clarify("Use a short affirmative comparison for a new phrase.")
        if phrase in phrases or re.sub("^" + AUX, "", phrase) in phrases:
            raise Clarify("That wording already has a meaning. Use a different phrase.")
        options = []
        for kind in ("order", "size"):
            edges = list(self.agent._facts(scope, kind))
            verdict, path = order({"facts": edges, "goal": (a, b)})
            if verdict in ("YES", "NO") and a != b:
                options.append((kind, verdict == "NO", path))
        if len(options) != 1:
            raise Clarify(
                "Give an example whose two names have exactly one known comparison, either order or size."
            )
        kind, reverse, path = options[0]
        self.db.execute(
            "INSERT INTO wording VALUES(?,?,?,?,?)",
            (scope, phrase, kind, reverse, example),
        )
        meaning = {
            ("order", False): "before",
            ("order", True): "after",
            ("size", False): "smaller than",
            ("size", True): "larger than",
        }[kind, reverse]
        return {
            "verdict": "LEARNED",
            "response": f"In this scope I will read '{phrase}' as '{meaning}'.",
            "meaning": meaning,
            "grounding": path,
        }

    def _turn(self, scope, text):
        phrases = PHRASES.copy()
        for phrase, kind, rev in self.db.execute(
            "SELECT phrase,kind,reverse FROM wording WHERE scope=?", (scope,)
        ):
            phrases[phrase] = (kind, bool(rev))
        if text.lower() == "cancel":
            self.db.execute("DELETE FROM pending_comparison WHERE scope=?", (scope,))
            return {"verdict": "CANCELLED", "response": "Cleared the pending question."}
        if text.lower().startswith("forget phrase "):
            phrase = text[14:].removesuffix(".").lower()
            removed = self.db.execute(
                "DELETE FROM wording WHERE scope=? AND phrase=?", (scope, phrase)
            ).rowcount
            if not removed:
                raise Clarify("Which previously taught phrase should I forget?")
            return {
                "verdict": "FORGOTTEN",
                "response": "Removed the wording. Previously stored facts remain.",
            }
        if text.lower().startswith("learn from "):
            return self._learn(scope, text[11:].removesuffix("."), phrases)
        confirm = text.lower().removesuffix(".")
        if confirm in ("yes", "no"):
            row = self.db.execute(
                "SELECT query FROM pending_comparison WHERE scope=?", (scope,)
            ).fetchone()
            if not row:
                raise Clarify("What comparison are you answering?")
            pending = json.loads(row[0])
            kind = pending["query"][1]
            if not pending["gap"] or confirm == "no":
                raise Clarify(
                    "Please state the comparison explicitly. A negative answer may also mean a tie."
                )
            if sorted(self.agent._facts(scope, kind)) != [
                tuple(x) for x in pending["snapshot"]
            ]:
                raise Clarify("The observations changed. Please repeat the question.")
            left, right = pending["gap"]
            text = f"{left} {'before' if kind == 'order' else 'smaller than'} {right}"
        correction = text.lower().startswith("correction:")
        if correction:
            text = text[11:].strip()
        parts = re.split(
            r"\.\s+|;\s*|,?\s+and\s+then\s+",
            text.removesuffix("."),
            flags=re.IGNORECASE,
        )
        parts = [
            clause
            for part in parts
            for clause in (
                [part]
                if re.match(r"(?:what|which) ", part, re.IGNORECASE)
                else re.split(r",?\s+and\s+", part, flags=re.IGNORECASE)
            )
        ]
        if len(parts) > 16 or any("?" in p for p in parts[:-1]):
            raise Clarify("Use up to 16 sentences and put one question last.")
        entries = [parse(p, phrases) for p in parts]
        query = entries.pop() if entries[-1][0] != "tell" else None
        if any(op != "tell" for op, *_ in entries) or (
            correction and len(entries) != 1
        ):
            raise Clarify("Put the question last and specify one fact per correction.")
        changed = []
        for _, kind, a, b in entries:
            if a == b:
                raise Clarify("A strict comparison needs two different names.")
            old = self.agent._facts(scope, kind)
            if (b, a) in old and not correction:
                raise Clarify(
                    "That reverses a saved comparison. If intentional, repeat it with 'Correction:' first."
                )
            if correction and (b, a) not in old:
                raise Clarify("Which existing direct comparison should be reversed?")
            status = self.agent._record(scope, kind, a, b, "user statement")
            facts = list(self.agent._facts(scope, kind))
            if order({"facts": facts, "goal": (a, b)})[0] == "CONTRADICTION":
                raise Clarify(
                    "That would create a cycle. Check the earlier comparisons and correct one first."
                )
            changed.append((kind, a, b, status))
        if not query:
            row = self.db.execute(
                "SELECT query FROM pending_comparison WHERE scope=?", (scope,)
            ).fetchone()
            if row:
                query = json.loads(row[0])["query"]
            else:
                return {
                    "verdict": "STORED",
                    "response": "Recorded the comparisons.",
                    "facts": changed,
                }
        op, kind, a, b = query
        facts = self.agent._facts(scope, kind)
        edges = list(facts)
        verdict, path = order({"facts": edges, "goal": (a, b)})
        missing = gap(edges, (a, b)) if verdict == "UNKNOWN" else None
        if missing:
            x, y = missing
            if chain(edges, a, y) and chain(edges, x, b):
                missing = y, x
        response = answer_text(kind, (a, b), verdict, path, missing)
        choice = None
        if op in ("choose", "choose_last") and verdict in ("YES", "NO"):
            if a == b:
                raise Clarify("Which two distinct items should I compare?")
            choice = path[-1] if op == "choose_last" else path[0]
            response = (
                f"{choice}. Evidence: "
                + (" before " if kind == "order" else " smaller than ").join(path)
                + "."
            )
            verdict = "ANSWER"
        self.db.execute("DELETE FROM pending_comparison WHERE scope=?", (scope,))
        if verdict == "UNKNOWN":
            self.db.execute(
                "INSERT INTO pending_comparison VALUES(?,?)",
                (
                    scope,
                    json.dumps(
                        {"query": query, "gap": missing, "snapshot": sorted(edges)}
                    ),
                ),
            )
            if not missing:
                response += " Tell me a comparison that connects them."
        self.agent.graph._append(
            text,
            response,
            context=scope,
            kind="dialogue",
            source="comparison graph",
            verified=verdict in ("ANSWER", "YES", "NO"),
        )
        return {
            "verdict": verdict,
            "response": response,
            "choice": choice,
            "facts": changed,
            "gap": missing,
            "evidence": [[x, y, facts[x, y]] for x, y in pairwise(path)],
        }

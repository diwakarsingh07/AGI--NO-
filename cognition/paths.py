"""Controlled statements, ordered query plans and source-checked execution."""

import re

from cognition.evidence import NAME, WORD, triple

VALUE = rf"(?:{NAME}|-?\d+(?:\.\d+)?)"
MAX_HOPS = 6
# Each grammar declares the positions of subject, predicate and object.
PATTERNS = [
    (rf"The ({WORD}) (?:of|for) ({NAME}) is ({VALUE})", (2, 1, 3)),
    (rf"({NAME}) (?:has|lists) ({VALUE}) as its ({WORD})", (1, 3, 2)),
    (rf"({NAME})'s ({WORD}) is ({VALUE})", (1, 2, 3)),
    (rf"({VALUE}) (?:is|serves as) the ({WORD}) (?:of|for) ({NAME})", (3, 2, 1)),
    (rf"For ({NAME}), (?:the )?(?:recorded )?({WORD}) is ({VALUE})", (1, 2, 3)),
]
RESERVED = {"UNKNOWN", "CONFLICT"}


def claim(body):
    text = body.strip().replace("’", "'")
    parsed = triple(text)
    if not parsed:
        for pattern, order in PATTERNS:
            match = re.fullmatch(pattern + r"\.?", text)
            if match:
                parsed = tuple(match[i] for i in order)
                break
    if parsed and not RESERVED.intersection(parsed):
        return parsed
    return None


def plan(question):
    """Parse a small language, refusing unsupported qualifiers or instructions."""
    text = " ".join(question.strip().replace("’", "'").split()).rstrip("?.")
    if not 1 <= len(text) <= 512:
        return None
    text = re.sub(
        r"^(?:[Ww]hat is|[Ii]dentify|[Ff]ind|[Gg]ive|[Nn]ame|I need|[Ww]hich) ",
        "",
        text,
    )
    # Require a whole query. Never drop arbitrary words such as 'not'.
    text = re.sub(r"^the ", "", text)
    direct = re.fullmatch(
        rf"For ({NAME}), (?:what is )?(?:the )?(?:recorded )?({WORD})", text
    )
    if direct:
        return direct[1], (direct[2],)
    text = re.sub(
        r" (?:assigned to|is listed for|listed for|belongs to|for) ", " of ", text
    )
    text = re.sub(rf" of the {WORD} ({NAME})$", r" of \1", text)
    chain = text.split(", then give its ")
    if not all(re.fullmatch(WORD, x) for x in chain[1:]):
        return None
    parts = re.split(r" of (?:the )?", chain[0])
    owner = parts.pop().split("'s ")
    roles = owner[1:] + parts[::-1] + chain[1:]
    if (
        not re.fullmatch(NAME, owner[0])
        or owner[0] in RESERVED
        or not 1 <= len(roles) <= MAX_HOPS
        or any(not re.fullmatch(WORD, x) for x in roles)
    ):
        return None
    return owner[0], tuple(roles)


def follow(question, lookup, budget=MAX_HOPS):
    """Look up every matching assertion for each step. Stop at the first unresolved step."""
    parsed = plan(question)
    trace = []
    if not parsed:
        return "UNKNOWN", trace, "unsupported_question"
    return follow_path(*parsed, lookup, budget)


def follow_path(subject, relations, lookup, budget=MAX_HOPS):
    """Run an ordered relation sequence without parsing or synthesizing a question."""
    trace = []
    if not relations:
        return "UNKNOWN", trace, "no_concept"
    for relation in relations:
        if len(trace) >= budget:
            return "UNKNOWN", trace, "budget"
        rows = list(lookup(subject, relation))
        values = sorted({v for v, _ in rows})
        trace.append(
            {
                "subject": subject,
                "relation": relation,
                "values": values,
                "sources": [s for _, s in rows],
            }
        )
        if not rows:
            return "UNKNOWN", trace, "missing"
        if len(values) > 1:
            return "CONFLICT", trace, "conflict"
        subject = values[0]
    return subject, trace, "complete"


def check(question, passages):
    triples = {}
    for source, text in passages:
        fact = claim(text)
        if fact:
            subject, relation, value = fact
            triples.setdefault((subject, relation), []).append((value, source))
    return follow(question, lambda s, r: triples.get((s, r), []))

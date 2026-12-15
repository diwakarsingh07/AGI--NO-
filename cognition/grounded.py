"""Learn local word meanings from repeated QA evidence without question frames."""

import json
import re
from collections import defaultdict

from cognition.paths import MAX_HOPS, follow_path
from cognition.phrasing import lookup, routes
from neural.pair_order import features, sort_cues, train


def parse(lib, q):
    if not isinstance(q, str) or not 1 <= len(q) <= 512:
        raise ValueError("Expected a question of 1..512 characters")
    text = re.sub(r"['’]s\b", " ", q)
    if re.search(r"[^\w\s.,?]", text):
        return None
    words = re.findall(r"\w+", text)
    if not words or len(words) > 60:
        return None
    marks = ",".join("?" for _ in words)
    nodes = {
        row[0]
        for row in lib.db.execute(
            "SELECT DISTINCT subject FROM research_fact WHERE scope=? AND subject IN ("
            + marks
            + ")",
            (lib.scope, *words),
        )
    }
    indexes = [i for i, w in enumerate(words) if w in nodes]
    if len(indexes) != 1:
        return None
    pos = indexes[0]
    anchor = words[pos]
    # Keep grammatical marking of the subject, without feeding its identity to the learner.
    words[pos] = (
        "possessive" if re.search(r"\b" + re.escape(anchor) + r"['’]s\b", q) else "bare"
    )
    return anchor, pos, [w.casefold() for w in words]


def trace(lib, root, path, budget=MAX_HOPS):
    return follow_path(root, path, lambda a, k: lookup(lib, a, k), budget)


def read_rows(lib, rows, minimum):
    if not isinstance(rows, list) or not minimum <= len(rows) <= 64:
        raise ValueError(
            f"Expected {minimum}..64 question and answer pairs per section"
        )
    result = []
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or not all(isinstance(x, str) and x.strip() for x in row)
        ):
            raise ValueError("Use [question, answer] string pairs")
        q, y = row
        parsed = parse(lib, q)
        if not parsed or y in ("UNKNOWN", "CONFLICT") or len(y) > 128:
            raise ValueError(
                "Each lesson needs one known subject and a definite answer"
            )
        result.append((*parsed, y))
    return result


def learn_words(lib, examples):
    groups = defaultdict(list)
    for root, pos, words, y in examples:
        paths = routes(lib, root, y)
        if not paths:
            raise ValueError("Example lacks a supported path of one to three steps")
        for word in sorted(set(words[:pos] + words[pos + 1 :])):
            groups[word].append((root, paths))
    lexicon = {}
    unresolved = {}
    for word, rows in groups.items():
        if len({s for s, _ in rows}) < 2:
            continue
        shared = set.intersection(*(p for _, p in rows))
        if len(shared) == 1:
            lexicon[word] = list(shared.pop())
        if len(shared) > 1:
            unresolved[word] = sorted(shared)
    return lexicon, unresolved


def probe(lib, unresolved, blocked):
    """Return one real subject separating two otherwise equivalent routes."""
    subjects = lib.db.execute(
        "SELECT DISTINCT subject FROM research_fact WHERE scope=? ORDER BY subject LIMIT 128",
        (lib.scope,),
    )
    for (node,) in subjects:
        if node in blocked:
            continue
        for word, options in sorted(unresolved.items())[:4]:
            answers = {}
            for path in options[:8]:
                value, _, status = trace(lib, node, path)
                if status == "complete":
                    answers[value] = path
                if len(answers) > 1:
                    return {"word": word, "subject": node, "alternatives": answers}
    return None


def cues_for(lexicon, pos, words):
    return [
        (i, lexicon[word])
        for i, word in enumerate(words)
        if i != pos and word in lexicon
    ]


def compile_path(model, parsed):
    root, pos, words = parsed
    unknown = set(words[:pos] + words[pos + 1 :]) - set(model["vocabulary"])
    if unknown:
        return None, "unseen_word"
    cues = cues_for(model["meanings"], pos, words)
    if not cues:
        return None, "no_concept"
    if sum(len(path) for _, path in cues) > MAX_HOPS:
        return None, "budget"
    # An unobserved attachment across the subject can reverse a valid graph path.
    if cues[0][0] < pos < cues[-1][0] and words[pos] not in model["mixed_markers"]:
        return None, "uncertain_order"
    ordered = sort_cues(model["net"], cues, pos, len(words), model["layouts"])
    if not ordered:
        return None, "uncertain_order"
    return [role for _, roles in ordered for role in roles], "ok"


def induce(lib, lesson, *, extend=False):
    if not isinstance(lesson, dict):
        raise ValueError("Expected examples, combinations and checks")
    try:
        return _induce(lib, lesson, extend)
    except OverflowError as exc:
        raise ValueError("Too many sources supporting one relation") from exc


def _induce(lib, lesson, extend):
    with lib.db:
        lib.db.execute("BEGIN IMMEDIATE")
        keys = ("examples", "combinations", "checks")
        if set(lesson) - set(keys) or not all(
            isinstance(x, list) for x in lesson.values()
        ):
            raise ValueError("Unknown section or malformed lesson")
        if extend:
            row = lib.db.execute(
                "SELECT model FROM research_induced WHERE scope=?", (lib.scope,)
            ).fetchone()
            if not row or "lesson" not in json.loads(row[0]):
                raise ValueError("Run discover first")
            old = json.loads(row[0])["lesson"]
            if not lesson.get("checks"):
                raise ValueError("Include a separate check for the extension")
            lesson = {k: old[k] + lesson.get(k, []) for k in keys}
        examples = read_rows(lib, lesson.get("examples"), 4)
        combos = read_rows(lib, lesson.get("combinations"), 2)
        checks = read_rows(lib, lesson.get("checks"), 1)
        if {r[0] for r in examples + combos} & {r[0] for r in checks}:
            raise ValueError("Checks require distinct subjects outside training")
        lexicon, unresolved = learn_words(lib, examples)
        for _, pos, words, _ in examples:
            if len(cues_for(lexicon, pos, words)) != 1:
                return {
                    "status": "ambiguous_words",
                    "probe": probe(
                        lib, unresolved, {r[0] for r in examples + combos + checks}
                    ),
                    "hint": "Vary the surrounding words across subjects and concepts.",
                }
        pairs = []
        mixed_markers = set()
        layouts = []
        for root, pos, words, y in combos:
            cues = cues_for(lexicon, pos, words)
            if len(cues) != 2:
                return {"status": "expected_two_concepts"}
            (a, x), (b, z) = cues
            if a < pos < b:
                mixed_markers.add(words[pos])
            fits = []
            for path in (x + z, z + x):
                answer, _, status = trace(lib, root, path)
                fits.append(status == "complete" and answer == y)
            if sum(fits) != 1:
                return {
                    "status": "ambiguous_order" if all(fits) else "unsupported_order"
                }
            f = features(a, b, pos, len(words))
            pairs.append((f, int(fits[0])))
            if f[1:3] not in layouts:
                layouts.append(f[1:3])
        if len({label for _, label in pairs}) < 2:
            return {"status": "need_both_orders"}
        model = {
            "meanings": lexicon,
            "net": train(pairs),
            "layouts": layouts,
            "mixed_markers": sorted(mixed_markers),
            "vocabulary": sorted(
                {
                    w
                    for _, pos, words, _ in examples + combos
                    for i, w in enumerate(words)
                    if i != pos
                }
            ),
        }
        supports = []
        for root, pos, words, label in examples + combos + checks:
            path, why = compile_path(model, (root, pos, words))
            if not path:
                return {"status": "failed_check", "reason": why}
            answer, _, status = trace(lib, root, path)
            if status != "complete" or answer != label:
                return {"status": "failed_check", "reason": "answer_mismatch"}
            supports.append([root, path, label])
        model["supports"] = supports
        model["lesson"] = lesson
        lib.db.execute(
            "INSERT OR REPLACE INTO research_induced VALUES(?,?)",
            (lib.scope, json.dumps(model)),
        )
        return {
            "status": "learned",
            "meanings": lexicon,
            "order_pairs": len(pairs),
            "checks": len(checks),
        }


def infer(lib, question, budget):
    row = lib.db.execute(
        "SELECT model FROM research_induced WHERE scope=?", (lib.scope,)
    ).fetchone()
    if not row:
        return "UNKNOWN", [], "untrained"
    parsed = parse(lib, question)
    if not parsed:
        return "UNKNOWN", [], "need_one_subject"
    model = json.loads(row[0])
    path, reason = compile_path(model, parsed)
    if not path:
        return "UNKNOWN", [], reason
    for root, old_path, expected in model["supports"]:
        got, _, status = trace(lib, root, old_path)
        if status != "complete" or got != expected:
            return "UNKNOWN", [], "stale_lesson"
    return trace(lib, parsed[0], path, budget)

"""Reproducible synthetic dossiers. Keep answer keys outside the reader."""

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass

DOMAINS = {
    "software": ("module", "maintainer", "office", "release", "mirror"),
    "museum": ("exhibit", "curator", "gallery", "donor", "wing"),
    "transit": ("route", "operator", "depot", "terminal", "station"),
    "publishing": ("book", "editor", "publisher", "artist", "imprint"),
}


@dataclass(frozen=True)
class Case:
    uid: str
    category: str
    domain: str
    question: str
    answer: str
    evidence: tuple
    supplied: tuple
    family: str
    subject: str


def build(split):
    if split not in ("dev", "final"):
        raise ValueError("Choose dev or final")
    dev = split == "dev"
    rng = random.Random(703 if dev else 881)
    docs = {}
    cases = []
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    identifiers = set()

    def token():
        while True:
            label = ("R" if dev else "V") + "".join(rng.choices(alphabet, k=5))
            if label not in identifiers:
                identifiers.add(label)
                return label

    def add(text):
        key = split + "-" + hashlib.sha256(text.encode()).hexdigest()[:12]
        if key in docs:
            raise ValueError("Duplicate passage")
        docs[key] = text
        return key

    def statement(name, key, val):
        if dev:
            return rng.choice(
                [f"The {key} of {name} is {val}.", f"{name} lists {val} as its {key}."]
            )
        return rng.choice(
            [
                f"{val} serves as the {key} for {name}.",
                f"For {name}, the recorded {key} is {val}.",
            ]
        )

    for i in range(100):
        domain = list(DOMAINS)[i % 4]
        noun, link, tail, other, extra = DOMAINS[domain]
        group = (
            "direct"
            if i < 40
            else "multi"
            if i < 70
            else "conflict"
            if i < 85
            else "missing"
        )
        subject = token()
        attr = rng.choice([link, other, extra]) if group != "multi" else link
        alt = rng.choice([v for v in [link, other, extra] if v != attr])
        single = (
            [
                f"What is the {attr} of {subject}?",
                f"Which {attr} is listed for {subject}?",
                f"Name the {attr} for the {noun} {subject}.",
            ]
            if dev
            else [
                f"Identify {subject}'s {attr}.",
                f"For {subject}, what is the recorded {attr}?",
                f"I need the {attr} assigned to {subject}.",
            ]
        )
        joint = (
            [
                f"What is the {tail} of the {attr} of {subject}?",
                f"Which {tail} belongs to the {attr} listed for {subject}?",
            ]
            if dev
            else [
                f"Identify the {tail} for {subject}'s {attr}.",
                f"Find {subject}'s {attr}, then give its {tail}.",
            ]
        )
        patterns = joint if group == "multi" else single
        index = rng.randrange(len(patterns))
        family = f"{split}-{'join' if group == 'multi' else 'single'}-{index}"
        distractors = [
            add(statement(subject, alt, token())),
            add(statement(token(), attr, token())),
        ]
        facts = []
        value = token()
        if group != "missing":
            facts.append(add(statement(subject, attr, value)))
        if group == "multi":
            end = token()
            facts.append(add(statement(value, tail, end)))
            distractors.append(add(statement(value, extra, token())))
            value = end
        elif group == "conflict":
            facts.append(add(statement(subject, attr, token())))
            value = "CONFLICT"
        elif group == "missing":
            value = "UNKNOWN"
        context = facts + distractors
        rng.shuffle(context)
        cases.append(
            Case(
                f"{split}-{i:03d}",
                group,
                domain,
                patterns[index],
                value,
                tuple(facts),
                tuple(context),
                family,
                subject,
            )
        )
    rng.shuffle(cases)
    return dict(sorted(docs.items())), cases


def validate():
    sets = []
    for split in ("dev", "final"):
        docs, cases = build(split)
        if Counter(c.category for c in cases) != {
            "direct": 40,
            "multi": 30,
            "conflict": 15,
            "missing": 15,
        }:
            raise ValueError("Category imbalance")
        if (
            len({c.question for c in cases}) != 100
            or len({c.subject for c in cases}) != 100
        ):
            raise ValueError("Duplicate questions or subjects")
        for c in cases:
            if not set(c.evidence) <= set(c.supplied) <= set(docs):
                raise ValueError("Missing source")
            if (
                c.category in ("direct", "multi")
                and c.answer not in docs[c.evidence[-1]]
            ):
                raise ValueError("Answer missing from label source")
        names = {
            n for text in docs.values() for n in re.findall(r"\b[RV][a-z]{5}\b", text)
        }
        wording = {c.question.replace(c.subject, "<name>").lower() for c in cases}
        sets.append((set(docs.values()), names, wording))
    if any(a & b for a, b in zip(*sets)):
        raise ValueError("Overlapping splits")
    return {"dev": 100, "final": 100, "overlapping_sources_subjects_families": 0}


def fingerprint(docs, cases):
    data = json.dumps([docs, [vars(c) for c in cases]], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()

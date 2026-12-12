"""Constrained parser. Reject unsupported syntax instead of guessing facts."""
import re


def parse(text):
    text = " ".join(text.split())
    question = re.fullmatch(r"(.+)\. Is (\w+) before (\w+)\?", text, re.I)
    if question:
        facts = []
        for clause in question[1].split(". "):
            pair = re.fullmatch(r"(\w+) before (\w+)", clause, re.I)
            if not pair:
                raise ValueError("Unsupported ordering fact")
            facts.append(pair.groups())
        return dict(task="order", facts=facts, goal=question.groups()[1:])
    ratio = re.fullmatch(
        r"(?:AP sum ratio|The sums? of n terms of two arithmetic series (?:are|is) in the ratio(?: of)?)"
        r" *\( *([+-]?\d+)n *([+-] *\d+) *\) *: *\( *([+-]?\d+)n *([+-] *\d+) *\)"
        r"(?:\. Find the ratio of their nth terms?\.?)?", text, re.I)
    if ratio:
        return dict(task="ap", coefficients=tuple(int(v.replace(" ", "")) for v in ratio.groups()))
    raise ValueError("Expected ordering facts and question, or AP sum ratio (an+b):(cn+d)")

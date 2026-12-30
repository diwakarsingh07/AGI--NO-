"""T010: English word-problem -> Python/SymPy translator & 50-item benchmark."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Optional

from v148.eval import wilson_ci
from v151.codeact import solve_codeact


_WORD_MATH_SYSTEM = (
    "Translate the math word problem into a short standalone Python script inside ```python```.\n"
    "Compute the answer step-by-step using Python or sympy, and print ONLY the final numeric answer on the last line.\n"
    "Use ONLY math, sympy, fractions, or decimal. Never import os/sys/subprocess."
)


def _extract_last_number(text: str) -> Optional[Decimal]:
    matches = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text.strip())
    if not matches:
        return None
    try:
        return Decimal(matches[-1].replace(",", ""))
    except InvalidOperation:
        return None


def solve_word_problem(
    problem: str,
    generate_fn: Callable[[str, str], str],
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Translate an English word problem into sandboxed Python/SymPy and execute it."""
    res = solve_codeact(
        f"Word problem (print ONLY the final number on the last line):\n{problem}",
        generate_fn=lambda _s, usr: generate_fn(_WORD_MATH_SYSTEM, usr),
        max_attempts=max_attempts,
    )
    num = _extract_last_number(res.answer) if res.ok else None
    return {
        "ok": res.ok and num is not None,
        "answer": format(num.normalize(), "f") if num is not None else None,
        "raw": res.answer,
        "attempts": res.attempts,
        "error": res.error,
    }


def word_problem_suite_50() -> list[dict[str, str]]:
    """Deterministic 50-item multi-step word-problem benchmark (shopping, rate, age, %)."""
    items: list[dict[str, str]] = []
    for i in range(1, 16):
        notebooks, pens = i + 2, i + 4
        total = notebooks * 12 + pens * 5
        items.append({
            "id": f"shop_{i:02d}",
            "question": f"Ravi buys {notebooks} notebooks at 12 rupees each and {pens} pens at 5 rupees each. What is the total cost?",
            "answer": str(total),
        })
    for i in range(1, 16):
        speed, hours = 30 + i * 2, i % 4 + 2
        dist = speed * hours
        items.append({
            "id": f"rate_{i:02d}",
            "question": f"A train travels at {speed} km/h for {hours} hours, stops, then goes {i * 5} km more. How many km in total?",
            "answer": str(dist + i * 5),
        })
    for i in range(1, 11):
        price = 100 * i
        disc = price * 20 // 100
        items.append({
            "id": f"pct_{i:02d}",
            "question": f"A jacket costs {price} dollars and is on a 20% discount. What is the sale price?",
            "answer": str(price - disc),
        })
    for i in range(1, 11):
        young = 10 + i
        old = young * 2 + 4
        items.append({
            "id": f"age_{i:02d}",
            "question": f"Asha is {young} years old. Her brother is 4 years older than twice Asha's age. What is the sum of their ages?",
            "answer": str(young + old),
        })
    return items


def eval_word_problems(
    generate_fn: Callable[[str, str], str],
    items: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Evaluate `solve_word_problem` on the 50-item suite with Wilson 95% CI."""
    suite = items if items is not None else word_problem_suite_50()
    correct = 0
    details = []
    for row in suite:
        out = solve_word_problem(row["question"], generate_fn=generate_fn, max_attempts=2)
        truth = Decimal(row["answer"])
        guess = Decimal(out["answer"]) if out["answer"] is not None else None
        is_ok = guess is not None and guess == truth
        if is_ok:
            correct += 1
        details.append({"id": row["id"], "ok": is_ok, "guess": out["answer"], "expected": row["answer"]})

    n = len(suite)
    lo, hi = wilson_ci(correct, n)
    acc = round(correct / n, 4) if n else 0.0
    return {
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "target_met": acc >= 0.50,
        "sample_failures": [d for d in details if not d["ok"]][:5],
    }

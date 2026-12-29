"""Statistically grounded evaluation suite for JARVIS V148.

Fixes the tiny N=2/N=4 validation problem from V147 by providing:
  - Wilson 95% confidence intervals on every accuracy metric
  - Deterministic 50-item offline math suite (zero network needed)
  - Separate tracking for familiar vs novel/recombined relation wording
  - Parseable `####` rate and clean `eos` stop rate
"""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Callable, Optional

from .solver import solve_math_prompt, parse_final_number


MIN_VAL_PER_FAMILY = 16
MIN_MATH_EVAL_N = 50


def wilson_ci(correct: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Return the Wilson score 95% confidence interval [low, high] for k/n."""
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def sem(values: list[float]) -> float:
    """Standard error of the mean."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var / len(values))


def synthetic_math_suite() -> list[dict[str, str]]:
    """Deterministic 50-item held-out math benchmark (arithmetic, %, linear equations)."""
    items: list[dict[str, str]] = []
    # 20 multi-step arithmetic items
    for i in range(1, 21):
        a, b, c = i * 3 + 2, i * 2 + 5, i + 1
        expr = f"({a} + {b}) * {c}"
        ans = (a + b) * c
        items.append({"id": f"arith_{i:02d}", "kind": "arithmetic", "question": f"Calculate {expr}", "answer": str(ans)})
    # 15 percentage items
    pcts = [5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 90]
    for i, pct in enumerate(pcts, 1):
        base = i * 20
        val = (Decimal(pct) / Decimal(100)) * Decimal(base)
        text = format(val.normalize(), "f")
        items.append({"id": f"pct_{i:02d}", "kind": "percentage", "question": f"What is {pct}% of {base}?", "answer": text})
    # 15 linear equation items
    for i in range(1, 16):
        m = (i % 5) + 2
        x_val = i + 1
        b = i * 3 - 2
        rhs = m * x_val + b
        items.append({
            "id": f"eq_{i:02d}",
            "kind": "equation",
            "question": f"Solve {m}*x + {b} = {rhs} for x",
            "answer": str(x_val),
        })
    return items


def evaluate_math_fn(
    solver_fn: Callable[[str], dict[str, Any]],
    items: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Evaluate any callable returning {'text': str, 'stop': str} on the math suite."""
    suite = items if items is not None else synthetic_math_suite()
    correct = 0
    parsed = 0
    eos = 0
    by_kind: dict[str, list[bool]] = {}
    for row in suite:
        out = solver_fn(row["question"])
        guess = parse_final_number(out.get("text", ""))
        truth = Decimal(row["answer"])
        is_eos = out.get("stop") == "eos"
        is_ok = (guess is not None) and (guess == truth) and is_eos
        if guess is not None:
            parsed += 1
        if is_eos:
            eos += 1
        if is_ok:
            correct += 1
        by_kind.setdefault(row["kind"], []).append(is_ok)

    n = len(suite)
    lo, hi = wilson_ci(correct, n)
    breakdown = {}
    for kind, flags in sorted(by_kind.items()):
        k_ok = sum(flags)
        k_lo, k_hi = wilson_ci(k_ok, len(flags))
        breakdown[kind] = {
            "correct": k_ok,
            "n": len(flags),
            "accuracy": round(k_ok / len(flags), 4),
            "wilson_95": [round(k_lo, 4), round(k_hi, 4)],
        }

    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "parsed_rate": round(parsed / n, 4) if n else 0.0,
        "eos_rate": round(eos / n, 4) if n else 0.0,
        "sufficient_sample": n >= MIN_MATH_EVAL_N,
        "by_kind": breakdown,
    }


def eval_symbolic_baseline() -> dict[str, Any]:
    """Run the offline 50-item math suite through the V148 symbolic solver."""
    def _run(q: str) -> dict[str, Any]:
        res = solve_math_prompt(q)
        return {"text": res.format_worked(), "stop": "eos" if res.ok else "error"}

    return evaluate_math_fn(_run)


def eval_relation_suite(model: Any, tok: Any, seed: int = 2) -> dict[str, Any]:
    """Score V147 familiar & novel relation wording with Wilson 95% CIs."""
    from v146.evaluate import tests
    from v147.model import generate

    out = {}
    for name, items in tests(seed).items():
        outputs = [generate(model, tok, q, 4) for q, _ in items]
        exact = sum(r["text"].strip() == a and r["stop"] == "eos" for r, (_, a) in zip(outputs, items))
        n = len(items)
        lo, hi = wilson_ci(exact, n)
        out[name] = {
            "n": n,
            "reader": sum(r["reader"] for r in outputs),
            "exact": exact,
            "accuracy": round(exact / n, 4) if n else 0.0,
            "wilson_95": [round(lo, 4), round(hi, 4)],
        }
    return out

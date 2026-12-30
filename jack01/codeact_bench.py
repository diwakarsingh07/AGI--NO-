"""T035: 20-Task multi-domain Code-Act benchmark (Physics, Combinatorics, Data, Strings)."""
from __future__ import annotations

from typing import Any, Callable

from v148.eval import wilson_ci
from v151.codeact import solve_codeact


CODEACT_BENCHMARK_20 = [
    # Physics (5)
    {"id": "phys_1", "domain": "physics", "problem": "Compute kinetic energy 0.5 * m * v^2 for m=4 kg, v=5 m/s. Print just the number.", "expected": "50"},
    {"id": "phys_2", "domain": "physics", "problem": "Using Ohm's law V = I * R, compute current I in amperes when V=24 and R=6. Print just the number.", "expected": "4"},
    {"id": "phys_3", "domain": "physics", "problem": "A ball is dropped from rest under g=9.8 m/s^2 for t=5 seconds. Compute distance s = 0.5 * g * t^2. Print just the number.", "expected": "122.5"},
    {"id": "phys_4", "domain": "physics", "problem": "Compute potential energy m * g * h for m=10, g=9.8, h=3. Print just the number.", "expected": "294"},
    {"id": "phys_5", "domain": "physics", "problem": "Compute momentum p = m * v for m=12, v=8. Print just the number.", "expected": "96"},
    # Combinatorics & Number Theory (5)
    {"id": "comb_1", "domain": "combinatorics", "problem": "Compute combinations C(10, 3). Print just the integer.", "expected": "120"},
    {"id": "comb_2", "domain": "combinatorics", "problem": "Count how many prime numbers exist between 1 and 50 inclusive. Print just the integer.", "expected": "15"},
    {"id": "comb_3", "domain": "combinatorics", "problem": "Compute the 12th Fibonacci number where F(1)=1, F(2)=1. Print just the integer.", "expected": "144"},
    {"id": "comb_4", "domain": "combinatorics", "problem": "Compute the sum of the digits of 2^20. Print just the integer.", "expected": "31"},
    {"id": "comb_5", "domain": "combinatorics", "problem": "Compute LCM of 12 and 18. Print just the integer.", "expected": "36"},
    # Data & Statistics (5)
    {"id": "data_1", "domain": "data", "problem": "Compute the median of [14, 3, 9, 21, 7]. Print just the number.", "expected": "9"},
    {"id": "data_2", "domain": "data", "problem": "Compute the arithmetic mean of [10, 20, 30, 40, 50]. Print just the number.", "expected": "30"},
    {"id": "data_3", "domain": "data", "problem": "Compute the sum of squares of [1, 2, 3, 4, 5]. Print just the integer.", "expected": "55"},
    {"id": "data_4", "domain": "data", "problem": "Given values [2, 4, 6, 8], compute population variance rounded to 1 decimal place. Print just the number.", "expected": "5"},
    {"id": "data_5", "domain": "data", "problem": "Compute weighted average of values [80, 90] with weights [1, 3]. Print just the number.", "expected": "87.5"},
    # Strings & Logic (5)
    {"id": "str_1", "domain": "strings", "problem": "Count the number of vowels (a,e,i,o,u) in 'Artificial Intelligence'. Print just the integer.", "expected": "10"},
    {"id": "str_2", "domain": "strings", "problem": "Reverse the word 'JARVIS' and print it in uppercase.", "expected": "SIVRAJ"},
    {"id": "str_3", "domain": "strings", "problem": "Check if 'racecar' is a palindrome. Print True or False.", "expected": "True"},
    {"id": "str_4", "domain": "strings", "problem": "Check if 'listen' and 'silent' are anagrams. Print True or False.", "expected": "True"},
    {"id": "str_5", "domain": "strings", "problem": "Count how many words are in 'the quick brown fox jumps'. Print just the integer.", "expected": "5"},
]


def _norm(s: str) -> str:
    val = s.strip().splitlines()[-1].strip() if s.strip() else ""
    if val.endswith(".0") and val[:-2].lstrip("-").isdigit():
        return val[:-2]
    return val


def eval_codeact_20(generate_fn: Callable[[str, str], str]) -> dict[str, Any]:
    """Run the 20-task multi-domain Code-Act benchmark."""
    passed = 0
    by_domain: dict[str, list[bool]] = {}
    rows = []

    for item in CODEACT_BENCHMARK_20:
        res = solve_codeact(item["problem"], generate_fn=generate_fn, max_attempts=3)
        got = _norm(res.answer) if res.ok else ""
        ok = res.ok and got == item["expected"]
        if ok:
            passed += 1
        by_domain.setdefault(item["domain"], []).append(ok)
        rows.append({
            "id": item["id"],
            "domain": item["domain"],
            "ok": ok,
            "attempts": res.attempts,
            "got": got,
            "expected": item["expected"],
        })

    n = len(CODEACT_BENCHMARK_20)
    lo, hi = wilson_ci(passed, n)
    breakdown = {
        dom: {"passed": sum(flags), "total": len(flags)}
        for dom, flags in sorted(by_domain.items())
    }
    return {
        "n": n,
        "passed": passed,
        "accuracy": round(passed / n, 4),
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "by_domain": breakdown,
        "failures": [r for r in rows if not r["ok"]],
    }

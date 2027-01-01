"""Strict step-by-step SymPy derivation verifier for Sovereign Symbolic Math Engine.

Parses every intermediate `lhs = rhs` step in a derivation. Discards any trace
containing an unverified algebraic leap; preserves tagged backtracking dead-ends.
"""
from __future__ import annotations

from typing import Any

import sympy as sp


def _sym_equal(lhs_s: str, rhs_s: str) -> tuple[bool, str]:
    try:
        lhs = sp.sympify(lhs_s)
        rhs = sp.sympify(rhs_s)
        diff = sp.simplify(sp.expand(lhs - rhs))
        return diff == 0, str(diff)
    except Exception as exc:
        return False, f"parse_error:{exc}"


def verify_derivation_steps(steps: list[dict[str, str]]) -> dict[str, Any]:
    """Verify every intermediate step of a structured derivation.

    Each step dict has:
      - `lhs`: symbolic expression
      - `rhs`: claimed equivalent expression
      - `tag`: optional (`"verified"` | `"backtrack_deadend"`)
    """
    if not steps:
        return {"accepted": False, "reason": "empty_derivation", "verified_steps": 0, "backtracks": 0}

    verified = 0
    backtracks = 0
    failures: list[dict[str, Any]] = []

    for idx, st in enumerate(steps):
        tag = st.get("tag", "verified")
        lhs = st.get("lhs", "").strip()
        rhs = st.get("rhs", "").strip()
        if not lhs or not rhs:
            failures.append({"step": idx, "reason": "missing_lhs_or_rhs"})
            continue
        ok, diff = _sym_equal(lhs, rhs)
        if tag == "backtrack_deadend":
            # Dead-end attempts from reinvent-from-scratch are explicitly retained only if tagged
            backtracks += 1
            continue
        if ok:
            verified += 1
        else:
            failures.append({"step": idx, "lhs": lhs, "rhs": rhs, "diff": diff})

    accepted = len(failures) == 0 and verified >= 1
    return {
        "accepted": accepted,
        "verified_steps": verified,
        "backtracks": backtracks,
        "failures": failures,
    }

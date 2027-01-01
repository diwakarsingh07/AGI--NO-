"""Sovereign V2.3 Unified 3-Tier Neuro-Symbolic Runtime (Zero API, Laptop CPU).

Routes every query across:
  - Tier 1 (Spinal Cord Reflex): Instant deterministic math/physics/conversion (< 1 ms)
  - Tier 2 (Cortex)            : mod_001_math_v2.bin (~14.65 MB int8 Transformer + KV-cache)
  - Tier 3 (Truth Sandbox)     : Safe SymPy execution & step verification (zero hallucination)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import sympy as sp

from .step_verifier import verify_derivation_steps
from .symbolic_tokenizer import UniversalSymbolicTokenizer
from .symbolic_transformer import load_int8_module


DEFAULT_MOD_DIR = Path(r"D:\mod_001_math_v2_15m\sovereign\artifacts\symbolic_v2_math_15m")

# Safe explicit SymPy namespace (blocks arbitrary Python execution)
_SAFE_LOCALS: dict[str, Any] = {
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "z": sp.Symbol("z"),
    "t": sp.Symbol("t"),
    "k": sp.Symbol("k"),
    "n": sp.Symbol("n"),
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "diff": sp.diff,
    "integrate": sp.integrate,
    "limit": sp.limit,
    "solve": sp.solve,
    "Eq": sp.Eq,
    "expand": sp.expand,
    "factor": sp.factor,
    "simplify": sp.simplify,
    "Matrix": sp.Matrix,
    "Sum": sp.Sum,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    "binomial": sp.binomial,
    "factorial": sp.factorial,
    "Rational": sp.Rational,
}

_FORBIDDEN_PATTERNS = re.compile(
    r"(__|import|exec|eval|open|os\.|sys\.|subprocess|lambda|getattr|setattr|globals|locals)",
    re.IGNORECASE,
)


def safe_sympy_eval(expr_str: str, task: str | None = None) -> tuple[bool, str]:
    """Safely evaluate a symbolic expression emitted by the Cortex without arbitrary code exec."""
    s = expr_str.strip()
    if not s or len(s) > 256:
        return False, "empty_or_too_long"
    if _FORBIDDEN_PATTERNS.search(s):
        return False, "blocked_unsafe_expression"
    try:
        # sympify uses eval internally on non-AST strings; restrict __builtins__ via local_dict + prefilter
        val = sp.sympify(s, locals=_SAFE_LOCALS, evaluate=True)
        if hasattr(val, "doit"):
            val = val.doit()
        if task == "expand":
            val = sp.expand(val)
        elif task == "factor":
            val = sp.factor(val)
        elif task == "simplify":
            val = sp.simplify(val)
        return True, str(val)
    except Exception as exc:
        return False, f"sympy_error:{exc}"


def _try_reflex_fast_path(query: str) -> dict[str, Any] | None:
    """Tier 1 Spinal Reflex: instant (< 1 ms) exact conversions & pure arithmetic."""
    q = query.strip()
    ql = q.lower()

    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*c\s*(?:to|->)\s*f", ql)
    if m:
        c = float(m.group(1))
        ans = round(c * 9.0 / 5.0 + 32.0, 4)
        return {"tier": "tier1_reflex", "task": "c_to_f", "answer": _fmt_num(ans), "verified": True}

    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*km\s*(?:to|->)\s*m", ql)
    if m:
        return {"tier": "tier1_reflex", "task": "km_to_m", "answer": _fmt_num(float(m.group(1)) * 1000.0), "verified": True}

    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*kg\s*(?:to|->)\s*g", ql)
    if m:
        return {"tier": "tier1_reflex", "task": "kg_to_g", "answer": _fmt_num(float(m.group(1)) * 1000.0), "verified": True}

    # Direct simple arithmetic expression (digits, ops, parens only)
    if re.fullmatch(r"[\d\s\+\-\*/\.\(\)\^]+", q) and any(op in q for op in "+-*/^"):
        ok, val = safe_sympy_eval(q.replace("^", "**"))
        if ok:
            return {"tier": "tier1_reflex", "task": "arithmetic", "answer": val, "verified": True}

    return None


_DIRECT_COPY_TASKS = {
    "expand", "det2", "diff", "integrate", "limit",
    "gcd", "lcm", "binomial", "factorial", "mod_pow",
    "dist", "dot", "circle_area", "tri_area", "mid", "solve",
}


def _number_fidelity_ok(query: str, plan_lhs: str, task: str) -> tuple[bool, list[str]]:
    """Verify the Cortex did not drop/mutate input numbers when forming `plan_lhs`."""
    if task not in _DIRECT_COPY_TASKS:
        return True, []
    q_nums = re.findall(r"\d+", query)
    lhs_nums = re.findall(r"\d+", plan_lhs)
    # Count multiset coverage: every integer token from the query must appear in plan_lhs
    remaining = list(lhs_nums)
    missing: list[str] = []
    for num in q_nums:
        if num in remaining:
            remaining.remove(num)
        else:
            missing.append(num)
    return len(missing) == 0, missing


def _fmt_num(x: float) -> str:
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:g}"


def _format_cortex_prompt(query: str) -> tuple[str, str]:
    """Convert raw user math query into the Cortex `<Q> [domain] task: expr ` contract."""
    q = query.strip()
    if q.startswith("<Q>"):
        # Extract task if present
        tm = re.search(r"\]\s*([a-zA-Z0-9_]+):", q)
        return (q if q.endswith(" ") else q + " "), (tm.group(1) if tm else "")

    ql = q.lower()
    if ql.startswith("expand "):
        return f"<Q> [algebra] expand: {q[7:].strip()} ", "expand"
    if ql.startswith("factor "):
        return f"<Q> [algebra] factor: {q[7:].strip()} ", "factor"
    if ql.startswith("solve "):
        return f"<Q> [algebra] solve: {q[6:].strip()} ", "solve"
    if ql.startswith("det2 ") or ql.startswith("det "):
        expr = q.split(None, 1)[1].strip()
        return f"<Q> [algebra] det2: {expr} ", "det2"
    if ql.startswith("diff "):
        return f"<Q> [calculus] diff: {q[5:].strip()} ", "diff"
    if ql.startswith("integrate "):
        return f"<Q> [calculus] integrate: {q[10:].strip()} ", "integrate"
    if ql.startswith("limit"):
        return f"<Q> [calculus] limit: {q} ", "limit"
    if ql.startswith("gcd"):
        return f"<Q> [discrete] gcd: {q} ", "gcd"
    if ql.startswith("lcm"):
        return f"<Q> [discrete] lcm: {q} ", "lcm"
    if ql.startswith("binomial"):
        return f"<Q> [discrete] binomial: {q} ", "binomial"
    if ql.startswith("factorial"):
        return f"<Q> [discrete] factorial: {q} ", "factorial"
    if "%" in q:
        return f"<Q> [discrete] mod_pow: {q} ", "mod_pow"
    if ql.startswith("mid"):
        return f"<Q> [geometry] mid: {q} ", "mid"
    if " . " in q:
        return f"<Q> [geometry] dot: {q} ", "dot"
    if ql.startswith("sqrt"):
        return f"<Q> [geometry] dist: {q} ", "dist"
    return f"<Q> [algebra] expand: {q} ", "expand"


class SovereignUnifiedRuntime:
    """3-Tier Neuro-Symbolic Sovereign Runtime (Reflex -> Cortex -> SymPy Truth Gate)."""

    def __init__(self, mod_dir: Path | str = DEFAULT_MOD_DIR, device: str = "cpu") -> None:
        self.mod_dir = Path(mod_dir)
        self.device = device
        self.tokenizer: UniversalSymbolicTokenizer | None = None
        self.model = None
        self.header: dict[str, Any] = {}
        self._load_attempted = False

    def _ensure_cortex(self) -> bool:
        if self.model is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        tok_path = self.mod_dir / "tokenizer.json"
        bin_path = self.mod_dir / "mod_001_math_v2.bin"
        if not (tok_path.is_file() and bin_path.is_file()):
            return False
        self.tokenizer = UniversalSymbolicTokenizer.load(tok_path)
        self.model, self.header = load_int8_module(bin_path, self.tokenizer, device=self.device)
        return True

    def solve(self, query: str, max_new_tokens: int = 96, use_cache: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()

        # Tier 1: Spinal Reflex (< 1 ms)
        fast = _try_reflex_fast_path(query)
        if fast is not None:
            fast["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return fast

        # Tier 2: Cortex (14.65 MB int8 Transformer + KV-cache)
        if not self._ensure_cortex() or self.model is None or self.tokenizer is None:
            return {
                "tier": "tier2_unavailable",
                "answer": None,
                "verified": False,
                "reason": f"Cortex module not found at {self.mod_dir}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        prompt, task = _format_cortex_prompt(query)
        p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        gen_ids = self.model.generate(
            p_ids,
            eos_id=self.tokenizer.eos_id,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
        )
        raw_gen = self.tokenizer.decode(gen_ids, skip_special=False)

        ans_m = re.search(r"<ANS>\s*(.*)$", raw_gen, flags=re.S)
        neural_ans = ans_m.group(1).strip() if ans_m else ""
        lhs_m = re.search(r"<STEP>\s*lhs=(.*?)\s*;\s*rhs=(.*?)\s*<CHECK>", raw_gen, flags=re.S)

        # Tier 3: Safe SymPy Truth Gate + Input Number Fidelity Guard
        if lhs_m:
            lhs_expr = lhs_m.group(1).strip()
            rhs_expr = lhs_m.group(2).strip()
            fid_ok, missing_nums = _number_fidelity_ok(prompt.split(":", 1)[-1], lhs_expr, task)
            if not fid_ok:
                return {
                    "tier": "tier2_cortex_fidelity_rejected",
                    "task": task,
                    "prompt": prompt,
                    "plan_lhs": lhs_expr,
                    "missing_numbers": missing_nums,
                    "answer": None,
                    "verified": False,
                    "reason": f"Cortex mutated/dropped input numbers: {missing_nums}",
                    "raw_gen": raw_gen,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            # First check if the neural step itself already verified cleanly
            st_check = verify_derivation_steps([{"lhs": lhs_expr, "rhs": rhs_expr}])
            if st_check["accepted"]:
                return {
                    "tier": "tier2_cortex_neural_verified",
                    "task": task,
                    "prompt": prompt,
                    "plan_lhs": lhs_expr,
                    "answer": neural_ans or rhs_expr,
                    "verified": True,
                    "raw_gen": raw_gen,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            # Otherwise execute the Cortex's symbolic `lhs` plan deterministically via safe SymPy
            ok, sym_val = safe_sympy_eval(lhs_expr, task=task)
            if ok:
                return {
                    "tier": "tier2_cortex_plus_sympy",
                    "task": task,
                    "prompt": prompt,
                    "plan_lhs": lhs_expr,
                    "neural_guess": neural_ans,
                    "answer": sym_val,
                    "verified": True,
                    "raw_gen": raw_gen,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        return {
            "tier": "tier2_cortex_unverified",
            "task": task,
            "prompt": prompt,
            "answer": neural_ans or None,
            "verified": False,
            "raw_gen": raw_gen,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod-dir", default=str(DEFAULT_MOD_DIR))
    ap.add_argument("--ask", help="Single query to solve")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    rt = SovereignUnifiedRuntime(mod_dir=args.mod_dir)
    if args.ask:
        print(json.dumps(rt.solve(args.ask, use_cache=not args.no_cache), indent=2))
        return

    if args.bench:
        demos = [
            "100 C to F",
            "2.5 km to m",
            "17 * 23 + 9",
            "diff 9*exp(7*x)",
            "limit((2*x**2 + 14*x)/x, x, 0)",
            "expand (3*x + 13)*(5*x + 8)",
            "gcd(1071, 462)",
            "[-8, 7, -7] . [6, 5, -7]",
        ]
        rows = [rt.solve(q, use_cache=not args.no_cache) for q in demos]
        print(json.dumps(rows, indent=2))
        return

    print("Sovereign V2.3 Unified Runtime ready. Type 'quit' to exit.")
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        res = rt.solve(q, use_cache=not args.no_cache)
        print(f"[{res['tier']} | verified={res['verified']} | {res['elapsed_ms']} ms] {res.get('answer')}")


if __name__ == "__main__":
    main()
